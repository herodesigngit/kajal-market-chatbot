import os
import re
import sys
import hashlib
import logging
import traceback
from contextlib import asynccontextmanager
from typing import TypedDict, Annotated, List, Optional, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("kajal_market")


# ==========================================
# ابزارهای کمکی (ماسک شماره و لاگ غیرهمگام)
# ==========================================
PERSIAN_DIGITS_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_digits(text: str) -> str:
    return text.translate(PERSIAN_DIGITS_MAP) if text else text


def mask_phone_numbers(text: str) -> str:
    if not text:
        return text
    normalized = normalize_digits(text)
    pattern = re.compile(r"(?<!\d)(?:\+98|0098|0)?(9\d{2})[\s\-]?(\d{3})[\s\-]?(\d{3,4})(?!\d)")

    def _replace(match: re.Match) -> str:
        prefix_part = match.group(1)
        last_part = match.group(3)
        return f"0{prefix_part}***{last_part}"

    return pattern.sub(_replace, normalized)


async def send_chat_log_to_dotnet(payload: dict):
    log_url = os.getenv("DOTNET_CHAT_LOG_URL")
    if not log_url:
        return
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(log_url, json=payload)
    except Exception as e:
        logger.warning("Failed sending chat log to .NET: %s", e)


# ==========================================
# 1. لایه سرویس (آماده اتصال به Web API دات‌نت)
# ==========================================
class KajalMarketService:
    @staticmethod
    def fetch_products(query: str = "") -> List[dict]:
        """
        در آینده این متد را به Endpoint واقعی کاتالوگ در بک‌اند .NET وصل کنید.
        """
        sample_products = [
            {
                "id": "p1",
                "name": "زودپز روگازی 6 لیتری پارس خزر",
                "price": "4,500,000 تومان",
                "stock": "موجود",
                "category": "پخت و پز",
                "image": "https://images.unsplash.com/photo-1584269600464-37b1b58a9fe7?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/pressure-cooker",
            },
            {
                "id": "p2",
                "name": "سرویس قابلمه گرانیتی 10 پارچه",
                "price": "6,800,000 تومان",
                "stock": "موجود",
                "category": "قابلمه",
                "image": "https://images.unsplash.com/photo-1556911220-e15b29be8c8f?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/granite-pot-set",
            },
            {
                "id": "p3",
                "name": "چرخ گوشت تفال مدل 3 کاره",
                "price": "9,200,000 تومان",
                "stock": "ناموجود",
                "category": "برقی",
                "image": "https://images.unsplash.com/photo-1590794056226-79ef3a8137e6?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/tefal-grinder",
            },
            {
                "id": "p4",
                "name": "آبمیوه‌گیری چهار کاره بوش",
                "price": "11,500,000 تومان",
                "stock": "موجود",
                "category": "برقی",
                "image": "https://images.unsplash.com/photo-1570222094114-d074f7e1e6e6?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/bosch-juicer",
            },
        ]
        if not query:
            return sample_products
        q = query.lower()
        return [
            p
            for p in sample_products
            if any(word in p["name"].lower() or word in p["category"] for word in q.split())
        ]

    @staticmethod
    def get_order_details(order_id: str) -> Optional[dict]:
        """اتصال به API پیگیری سفارش در .NET"""
        mock_orders_db = {
            "12345": {
                "phone": "09123456789",
                "status": "ارسال شده با پست پیشتاز (کد رهگیری: 987654)",
                "items": "سرویس قابلمه گرانیتی",
            },
            "67890": {
                "phone": "09987654321",
                "status": "در حال آماده‌سازی در انبار کژال مارکت",
                "items": "زودپز 6 لیتری پارس خزر",
            },
        }
        return mock_orders_db.get(order_id)

    @staticmethod
    def verify_order_ownership(order_id: str, phone: str) -> bool:
        order = KajalMarketService.get_order_details(order_id)
        return bool(order and order["phone"] == phone)


# ==========================================
# 2. وکتور دیتابیس Qdrant برای محصولات
# ==========================================
class ProductVectorStore:
    def __init__(self):
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = os.getenv("QDRANT_COLLECTION", "kajal_products")
        self.vector_size = 1536
        self.client: Optional[QdrantClient] = None
        self.embeddings: Optional[OpenAIEmbeddings] = None

        logger.info(
            "Qdrant config -> url_set=%s, api_key_set=%s, collection=%s",
            bool(self.url),
            bool(self.api_key),
            self.collection_name,
        )

        try:
            self.client = QdrantClient(url=self.url, api_key=self.api_key, timeout=15)
            self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            self._ensure_collection()
            logger.info("Qdrant client and collection initialized successfully.")
        except Exception as e:
            logger.error(
                "Failed initializing ProductVectorStore: %s\n%s",
                e,
                traceback.format_exc(),
            )

    def _ensure_collection(self):
        if not self.client:
            raise RuntimeError("Qdrant client is not initialized.")
        collections = [c.name for c in self.client.get_collections().collections]
        logger.info("Existing Qdrant collections: %s", collections)
        if self.collection_name not in collections:
            logger.info("Creating Qdrant collection '%s'...", self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="stock",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="category",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            logger.info("Collection '%s' and payload indexes created.", self.collection_name)

    @staticmethod
    def _to_point_id(product_id: str) -> int:
        digest = hashlib.md5(product_id.encode("utf-8")).hexdigest()
        return int(digest[:12], 16)

    @staticmethod
    def _build_product_text(p: dict) -> str:
        return f"{p.get('name', '')} - {p.get('category', '')}"

    def sync_products(self, products: List[dict]) -> int:
        if not products:
            return 0
        if not self.client or not self.embeddings:
            raise RuntimeError("ProductVectorStore is not ready (client or embeddings missing).")

        logger.info("Syncing %d products into '%s'...", len(products), self.collection_name)
        texts = [self._build_product_text(p) for p in products]
        vectors = self.embeddings.embed_documents(texts)

        points = [
            PointStruct(
                id=self._to_point_id(str(product["id"])),
                vector=vector,
                payload=product,
            )
            for product, vector in zip(products, vectors)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points)
        logger.info("Upserted %d points into Qdrant.", len(points))
        return len(points)

    def search_products(
        self,
        query: str,
        top_k: int = 4,
        only_in_stock: bool = False,
        category: Optional[str] = None,
        score_threshold: float = 0.28,
    ) -> List[dict]:
        if not self.client or not self.embeddings:
            logger.warning("search_products called while ProductVectorStore is not initialized.")
            return []

        query_vector = self.embeddings.embed_query(query)

        must_conditions = []
        if only_in_stock:
            must_conditions.append(
                FieldCondition(key="stock", match=MatchValue(value="موجود"))
            )
        if category:
            must_conditions.append(
                FieldCondition(key="category", match=MatchValue(value=category))
            )

        query_filter = Filter(must=must_conditions) if must_conditions else None

        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
            )
            raw_hits = response.points
        else:
            raw_hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
            )

        for idx, hit in enumerate(raw_hits, start=1):
            name = (hit.payload or {}).get("name", "نامشخص")
            score = getattr(hit, "score", 0.0)
            logger.info(
                "Raw search #%d | query='%s' | product='%s' | score=%.4f",
                idx,
                query,
                name,
                score,
            )

        filtered_hits = [
            hit for hit in raw_hits if getattr(hit, "score", 0.0) >= score_threshold
        ]

        return [hit.payload for hit in filtered_hits if hit.payload]


vector_store = ProductVectorStore()


# ==========================================
# 3. مدیریت وضعیت و نودهای LangGraph
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: Optional[str]
    user_query: str
    order_id: Optional[str]
    is_authenticated: bool
    waiting_for_support: bool
    products: List[dict]
    quick_replies: List[str]


class RouteQuery(BaseModel):
    intent: Literal[
        "order_status",
        "product_search",
        "faq",
        "consultation",
        "support_handover",
        "general",
        "out_of_scope",
    ] = Field(
        description="نیت کاربر بر اساس آخرین پیام."
    )


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_router = llm.with_structured_output(RouteQuery)


def classify_intent(state: AgentState):
    last_message = state["messages"][-1].content.strip()

    # اگر کاربر در مرحله ارسال نام و شماره برای پشتیبانی انسانی است
    if state.get("waiting_for_support"):
        return {
            "intent": "support_handover",
            "user_query": last_message,
            "products": [],
            "quick_replies": [],
        }

    system_prompt = """
    تو روتر هوشمند فروشگاه لوازم خانگی کژال مارکت هستی. فقط بر اساس پیام فعلی کاربر یکی از این نیت‌ها را انتخاب کن:
    - order_status: پیگیری وضعیت سفارش ثبت‌شده، کد مرسوله یا ارسال شماره سفارش ۵ رقمی.
    - product_search: جستجو یا پرسیدن قیمت، موجودی یا مشخصات یک محصول خاص.
    - faq: سوال درباره نحوه ثبت سفارش، شرایط ارسال، مرجوعی، گارانتی، ساعت کاری یا گزارش خطا در سایت و درگاه پرداخت.
    - consultation: راهنمایی خرید، مقایسه مدل‌ها یا پیشنهاد برای جهیزیه و آشپزخانه.
    - support_handover: درخواست ارتباط با کارشناس، اپراتور یا پشتیبانی انسانی.
    - general: سلام یا احوالپرسی ساده.
    - out_of_scope: سوالات کاملاً نامرتبط با لوازم آشپزخانه و خرید از کژال مارکت.
    """
    result = structured_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": last_message},
        ]
    )
    return {
        "intent": result.intent,
        "user_query": last_message,
        "products": [],
        "quick_replies": [],
    }


def guardrail_node(state: AgentState):
    return {
        "waiting_for_support": False,
        "messages": [
            AIMessage(
                content="متاسفم! من دستیار هوشمند **کژال مارکت** هستم و فقط می‌توانم در زمینه لوازم آشپزخانه، راهنمایی خرید محصولات و پیگیری سفارشات فروشگاه به شما کمک کنم."
            )
        ],
        "quick_replies": ["مشاهده سرویس قابلمه", "پیگیری سفارش", "شرایط ارسال کالا"],
    }


def order_status_node(state: AgentState):
    query = normalize_digits(state["user_query"])
    digits = "".join(filter(str.isdigit, query))

    if not state.get("is_authenticated"):
        if len(digits) == 5:
            if not KajalMarketService.get_order_details(digits):
                return {
                    "messages": [
                        AIMessage(
                            content=f"سفارشی با شماره **{digits}** پیدا نشد. لطفاً شماره سفارش صحیح را وارد کنید."
                        )
                    ],
                    "quick_replies": ["پیگیری سفارش دیگر", "ارتباط با پشتیبانی انسانی"],
                }
            return {
                "order_id": digits,
                "messages": [
                    AIMessage(
                        content=f"📦 شماره سفارش {digits} ثبت شد.\nبرای حفظ حریم خصوصی، لطفاً **شماره موبایلی** که با آن ثبت‌نام کرده‌اید را ارسال کنید."
                    )
                ],
            }
        elif len(digits) >= 10 and state.get("order_id"):
            order_id = state["order_id"]
            if KajalMarketService.verify_order_ownership(order_id, digits):
                order_info = KajalMarketService.get_order_details(order_id)
                return {
                    "is_authenticated": True,
                    "messages": [
                        AIMessage(
                            content=f"✅ **احراز هویت موفق!**\n\n📦 وضعیت سفارش {order_id}:\n- وضعیت: {order_info['status']}\n- اقلام: {order_info['items']}"
                        )
                    ],
                    "quick_replies": ["مشاهده محصولات جدید", "شرایط مرجوعی کالا"],
                }
            return {
                "messages": [
                    AIMessage(
                        content="❌ شماره موبایل وارد شده با این شماره سفارش مطابقت ندارد. لطفاً دوباره تلاش کنید."
                    )
                ],
                "quick_replies": ["تلاش مجدد با شماره دیگر"],
            }
        return {
            "messages": [
                AIMessage(
                    content="لطفاً برای پیگیری سفارش، ابتدا **شماره سفارش** ۵ رقمی خود را ارسال کنید."
                )
            ],
            "quick_replies": ["راهنمای ثبت سفارش", "ارتباط با پشتیبانی انسانی"],
        }
    else:
        order_info = KajalMarketService.get_order_details(state.get("order_id"))
        return {
            "messages": [
                AIMessage(
                    content=f"📦 **وضعیت سفارش شما ({state.get('order_id')}):**\n- وضعیت: {order_info['status']}\n- اقلام: {order_info['items']}"
                )
            ],
            "quick_replies": ["مشاهده محصولات پرفروش"],
        }


def product_search_node(state: AgentState):
    query = state["user_query"]
    in_stock_keywords = ["موجود", "موجوده", "دارید", "دارین"]
    only_in_stock = any(word in query for word in in_stock_keywords)

    matched = vector_store.search_products(
        query=query,
        top_k=4,
        only_in_stock=only_in_stock,
        score_threshold=0.28,
    )
    if matched:
        return {
            "messages": [AIMessage(content="محصولات مرتبط با جستجوی شما در کژال مارکت:")],
            "products": matched,
            "quick_replies": ["مشاوره خرید جهیزیه", "شرایط ارسال و گارانتی"],
        }
    return {
        "messages": [
            AIMessage(
                content="محصول دقیقی با این مشخصات پیدا نکردم. می‌توانید دسته‌بندی‌های دیگر را بررسی کنید:"
            )
        ],
        "quick_replies": ["سرویس قابلمه", "زودپز", "لوازم برقی آشپزخانه"],
    }


def faq_node(state: AgentState):
    q = state["user_query"]

    # تشخیص مشکل درگاه پرداخت یا خطای ثبت سفارش
    if any(k in q for k in ["درگاه", "پرداخت", "تراکنش", "خطا", "نتونستم", "مواجه شد"]):
        return {
            "messages": [
                AIMessage(
                    content=(
                        "⚠️ **راهنمای رفع مشکل درگاه پرداخت و ثبت سفارش:**\n"
                        "- در صورت روشن بودن فیلترشکن (VPN)، آن را خاموش کرده و دوباره تلاش کنید.\n"
                        "- از مرورگر به‌روز (مثل Chrome یا Safari) استفاده کنید و کش صفحه را رفرش نمایید.\n"
                        "- اگر مبلغی از حسابتان کسر شده و سفارش ثبت نشده، حداکثر تا ۷۲ ساعت به حساب شما برمی‌گردد.\n\n"
                        "اگر همچنان خطا ادامه دارد، می‌توانید از دکمه زیر برای ثبت فوری سفارش توسط کارشناس استفاده کنید."
                    )
                )
            ],
            "quick_replies": ["👨‍💻 ارتباط با پشتیبانی انسانی", "🛒 راهنمای ثبت سفارش"],
        }

    if any(k in q for k in ["ثبت سفارش", "چطور سفارش", "نحوه خرید"]):
        return {
            "messages": [
                AIMessage(
                    content=(
                        "🛒 **راهنمای ثبت سفارش در کژال مارکت:**\n"
                        "1. محصول مورد نظر را انتخاب و به سبد خرید اضافه کنید.\n"
                        "2. آدرس، مشخصات تحویل‌گیرنده و روش ارسال را وارد کنید.\n"
                        "3. پس از تکمیل پرداخت، کد سفارش برای پیگیری وضعیت در اختیار شما قرار می‌گیرد."
                    )
                )
            ],
            "quick_replies": ["مشاهده محصولات", "👨‍💻 ارتباط با پشتیبانی انسانی"],
        }

    return {
        "messages": [
            AIMessage(
                content=(
                    "ℹ️ **راهنمای کژال مارکت:**\n"
                    "- **ارسال:** تهران با پیک و شهرستان با پست پیشتاز.\n"
                    "- **مرجوعی:** تا ۷ روز ضمانت بازگشت کالا.\n"
                    "- **پشتیبانی:** پاسخگویی در ساعات اداری."
                )
            )
        ],
        "quick_replies": ["پیگیری سفارش", "راهنمای خرید محصول", "👨‍💻 ارتباط با پشتیبانی انسانی"],
    }


def consultation_node(state: AgentState):
    recommended = vector_store.search_products(
        query=state["user_query"],
        top_k=3,
        only_in_stock=True,
        score_threshold=0.28,
    )
    if not recommended:
        return {
            "messages": [
                AIMessage(
                    content="در حال حاضر محصول موجودی مطابق با این درخواست پیدا نکردم."
                )
            ],
            "products": [],
            "quick_replies": ["مشاهده سایر محصولات", "👨‍💻 ارتباط با پشتیبانی انسانی"],
        }

    catalog_text = "\n".join(
        [
            f"- {p['name']} (قیمت: {p['price']} | دسته: {p['category']})"
            for p in recommended
        ]
    )
    prompt = (
        "تو مشاور فروش لوازم آشپزخانه در کژال مارکت هستی. "
        "فقط و فقط از روی محصولات موجود زیر پیشنهاد بده، دلیل انتخاب را کوتاه و کاربردی توضیح بده "
        "و هیچ محصول یا قیمتی از خودت نساز:\n"
        f"{catalog_text}"
    )
    ai_res = llm.invoke(
        [{"role": "system", "content": prompt}] + state["messages"][-4:]
    )
    return {
        "messages": [ai_res],
        "products": recommended,
        "quick_replies": ["مقایسه قیمت‌ها", "شرایط ارسال و مرجوعی"],
    }


def support_handover_node(state: AgentState):
    query = state["user_query"]
    normalized = normalize_digits(query)

    # مرحله اول: کاربر تازه درخواست پشتیبانی انسانی داده است
    if not state.get("waiting_for_support"):
        return {
            "waiting_for_support": True,
            "messages": [
                AIMessage(
                    content=(
                        "👨‍💻 برای ارتباط با **کارشناس پشتیبانی کژال مارکت**، لطفاً **نام و شماره تماس** خود را در یک پیام ارسال کنید تا همکاران ما در سریع‌ترین زمان با شما تماس بگیرند."
                    )
                )
            ],
            "quick_replies": ["انصراف و بازگشت به منو"],
        }

    # اگر کاربر انصراف داد
    if "انصراف" in query or "بازگشت" in query:
        return {
            "waiting_for_support": False,
            "messages": [
                AIMessage(content="درخواست ارتباط با پشتیبانی لغو شد. چطور می‌توانم کمکتان کنم؟")
            ],
            "quick_replies": ["مشاهده محصولات", "پیگیری سفارش", "شرایط ارسال"],
        }

    # مرحله دوم: کاربر نام و شماره تماس را فرستاده است
    digits = "".join(filter(str.isdigit, normalized))
    if len(digits) < 8:
        return {
            "waiting_for_support": True,
            "messages": [
                AIMessage(
                    content="لطفاً برای ثبت درخواست تماس، **شماره موبایل یا تلفن معتبر** خود را هم همراه نام وارد کنید."
                )
            ],
            "quick_replies": ["انصراف و بازگشت به منو"],
        }

    return {
        "waiting_for_support": False,
        "messages": [
            AIMessage(
                content=(
                    f"✅ **درخواست شما ثبت شد!**\n"
                    f"اطلاعات تماس شما برای واحد پشتیبانی **کژال مارکت** ارسال گردید و کارشناسان ما در کوتاه‌ترین زمان با شما تماس خواهند گرفت."
                )
            )
        ],
        "quick_replies": ["مشاهده محصولات پرفروش", "شرایط ارسال و مرجوعی"],
    }


def general_node(state: AgentState):
    return {
        "waiting_for_support": False,
        "messages": [
            AIMessage(
                content="سلام! به پشتیبانی هوشمند **کژال مارکت** خوش آمدید. چطور می‌توانم در خرید لوازم آشپزخانه یا پیگیری سفارشات کمکتان کنم؟"
            )
        ],
        "quick_replies": [
            "📦 پیگیری وضعیت سفارش",
            "💡 مشاوره خرید لوازم آشپزخانه",
            "🚚 شرایط ارسال و مرجوعی",
            "👨‍💻 ارتباط با پشتیبانی انسانی",
        ],
    }


workflow = StateGraph(AgentState)
workflow.add_node("router", classify_intent)
workflow.add_node("guardrail", guardrail_node)
workflow.add_node("order_status", order_status_node)
workflow.add_node("product_search", product_search_node)
workflow.add_node("faq", faq_node)
workflow.add_node("consultation", consultation_node)
workflow.add_node("support_handover", support_handover_node)
workflow.add_node("general", general_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    lambda s: s["intent"],
    {
        "order_status": "order_status",
        "product_search": "product_search",
        "faq": "faq",
        "consultation": "consultation",
        "support_handover": "support_handover",
        "general": "general",
        "out_of_scope": "guardrail",
    },
)
for n in [
    "guardrail",
    "order_status",
    "product_search",
    "faq",
    "consultation",
    "support_handover",
    "general",
]:
    workflow.add_edge(n, END)

memory = MemorySaver()
langgraph_app = workflow.compile(checkpointer=memory)


# ==========================================
# 4. تنظیمات FastAPI و سینک خودکار
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI lifespan starting...")
    try:
        products = KajalMarketService.fetch_products("")
        vector_store.sync_products(products)
    except Exception as e:
        logger.error("Error during initial Qdrant sync: %s\n%s", e, traceback.format_exc())
    yield
    logger.info("FastAPI lifespan shutting down.")


app = FastAPI(title="Kajal Market API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    intent: str
    products: List[dict] = []
    quick_replies: List[str] = []


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "qdrant_ready": bool(vector_store.client),
        "collection": vector_store.collection_name,
    }


@app.post("/api/v1/products/sync")
def sync_catalog_endpoint():
    try:
        products = KajalMarketService.fetch_products("")
        count = vector_store.sync_products(products)
        return {"status": "synced", "indexed_count": count}
    except Exception as e:
        logger.error("Error in /products/sync: %s\n%s", e, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, background_tasks: BackgroundTasks):
    try:
        config = {"configurable": {"thread_id": req.session_id}}
        result = await langgraph_app.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
        bot_reply = result["messages"][-1].content
        detected_intent = result.get("intent", "unknown")

        log_payload = {
            "sessionId": req.session_id,
            "intent": detected_intent,
            "userMessage": mask_phone_numbers(req.message),
            "botReply": bot_reply,
        }
        background_tasks.add_task(send_chat_log_to_dotnet, log_payload)

        return ChatResponse(
            reply=bot_reply,
            intent=detected_intent,
            products=result.get("products", []),
            quick_replies=result.get("quick_replies", []),
        )
    except Exception as e:
        logger.error("Error in /chat: %s\n%s", e, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    
    
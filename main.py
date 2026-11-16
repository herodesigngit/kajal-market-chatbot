import os
from typing import TypedDict, Annotated, List, Optional, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==========================================
# 1. لایه سرویس (آماده اتصال به Web API دات‌نت شما)
# ==========================================
class KajalMarketService:
    @staticmethod
    def fetch_products(query: str = "") -> List[dict]:
        """
        TODO: در آینده این متد را با فراخوانی Web API دات‌نت خودتان جایگزین کنید
        مثلاً: requests.get("https://kajalmarket.com/api/products/search", params={"q": query})
        """
        sample_products = [
            {
                "id": "p1",
                "name": "زودپز روگازی 6 لیتری پارس خزر",
                "price": "4,500,000 تومان",
                "stock": "موجود",
                "category": "پخت و پز",
                "image": "https://images.unsplash.com/photo-1584269600464-37b1b58a9fe7?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/pressure-cooker"
            },
            {
                "id": "p2",
                "name": "سرویس قابلمه گرانیتی 10 پارچه",
                "price": "6,800,000 تومان",
                "stock": "موجود",
                "category": "قابلمه",
                "image": "https://images.unsplash.com/photo-1556911220-e15b29be8c8f?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/granite-pot-set"
            },
            {
                "id": "p3",
                "name": "چرخ گوشت تفال مدل 3 کاره",
                "price": "9,200,000 تومان",
                "stock": "ناموجود",
                "category": "برقی",
                "image": "https://images.unsplash.com/photo-1590794056226-79ef3a8137e6?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/tefal-grinder"
            },
            {
                "id": "p4",
                "name": "آبمیوه‌گیری چهار کاره بوش",
                "price": "11,500,000 تومان",
                "stock": "موجود",
                "category": "برقی",
                "image": "https://images.unsplash.com/photo-1570222094114-d074f7e1e6e6?auto=format&fit=crop&w=300&q=80",
                "url": "https://kajalmarket.com/product/bosch-juicer"
            }
        ]
        if not query:
            return sample_products
        q = query.lower()
        return [p for p in sample_products if any(word in p["name"].lower() or word in p["category"] for word in q.split())]

    @staticmethod
    def get_order_details(order_id: str) -> Optional[dict]:
        """TODO: اتصال به API پیگیری سفارش در .NET"""
        mock_orders_db = {
            "12345": {"phone": "09123456789", "status": "ارسال شده با پست پیشتاز (کد رهگیری: 987654)", "items": "سرویس قابلمه گرانیتی"},
            "67890": {"phone": "09987654321", "status": "در حال آماده‌سازی در انبار کژال مارکت", "items": "زودپز 6 لیتری پارس خزر"}
        }
        return mock_orders_db.get(order_id)

    @staticmethod
    def verify_order_ownership(order_id: str, phone: str) -> bool:
        order = KajalMarketService.get_order_details(order_id)
        return bool(order and order["phone"] == phone)

# ==========================================
# 2. مدیریت وضعیت گراف (همراه با کارت محصول و دکمه‌های سریع)
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: Optional[str]
    user_query: str
    order_id: Optional[str]
    is_authenticated: bool
    products: List[dict]
    quick_replies: List[str]

class RouteQuery(BaseModel):
    intent: Literal["order_status", "product_search", "faq", "consultation", "general", "out_of_scope"] = Field(
        description="نیت کاربر. اگر سوال خارج از حیطه لوازم آشپزخانه یا سفارشات بود، out_of_scope را انتخاب کن."
    )

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_router = llm.with_structured_output(RouteQuery)

def classify_intent(state: AgentState):
    recent_messages = state["messages"][-3:]
    last_message = state["messages"][-1].content
    system_prompt = """
    تو روتر هوشمند فروشگاه لوازم خانگی کژال مارکت هستی. نیت کاربر را انتخاب کن:
    - order_status: پیگیری سفارش یا ارسال شماره سفارش/شماره موبایل.
    - product_search: پرسیدن قیمت، موجودی یا مشخصات یک محصول خاص.
    - faq: سوال درباره شرایط ارسال، ضمانت، مرجوعی، ساعت کاری.
    - consultation: راهنمایی خرید، مقایسه محصولات یا پیشنهاد برای جهیزیه/آشپزخانه.
    - general: احوالپرسی.
    - out_of_scope: هرگونه سوال خارج از حیطه لوازم آشپزخانه، محصولات کژال مارکت یا پیگیری سفارشات.
    """
    result = structured_router.invoke([{"role": "system", "content": system_prompt}] + recent_messages)
    return {
        "intent": result.intent,
        "user_query": last_message,
        "products": [],
        "quick_replies": []
    }

def guardrail_node(state: AgentState):
    return {
        "messages": [AIMessage(content="متاسفم! من دستیار هوشمند **کژال مارکت** هستم و فقط می‌توانم در زمینه لوازم آشپزخانه، راهنمایی خرید محصولات و پیگیری سفارشات فروشگاه به شما کمک کنم.")],
        "quick_replies": ["مشاهده سرویس قابلمه", "پیگیری سفارش", "شرایط ارسال کالا"]
    }

def order_status_node(state: AgentState):
    query = state["user_query"]
    digits = "".join(filter(str.isdigit, query))
    
    if not state.get("is_authenticated"):
        if len(digits) == 5:
            if not KajalMarketService.get_order_details(digits):
                return {
                    "messages": [AIMessage(content=f"سفارشی با شماره **{digits}** پیدا نشد. لطفاً شماره سفارش صحیح را وارد کنید.")],
                    "quick_replies": ["پیگیری سفارش دیگر", "تماس با پشتیبانی"]
                }
            return {
                "order_id": digits,
                "messages": [AIMessage(content=f"📦 شماره سفارش {digits} ثبت شد.\nبرای حفظ حریم خصوصی، لطفاً **شماره موبایلی** که با آن ثبت‌نام کرده‌اید را ارسال کنید.")]
            }
        elif len(digits) >= 10 and state.get("order_id"):
            order_id = state["order_id"]
            if KajalMarketService.verify_order_ownership(order_id, digits):
                order_info = KajalMarketService.get_order_details(order_id)
                return {
                    "is_authenticated": True,
                    "messages": [AIMessage(content=f"✅ **احراز هویت موفق!**\n\n📦 وضعیت سفارش {order_id}:\n- وضعیت: {order_info['status']}\n- اقلام: {order_info['items']}")],
                    "quick_replies": ["مشاهده محصولات جدید", "شرایط مرجوعی کالا"]
                }
            return {
                "messages": [AIMessage(content="❌ شماره موبایل وارد شده با این شماره سفارش مطابقت ندارد. لطفاً دوباره تلاش کنید.")],
                "quick_replies": ["تلاش مجدد با شماره دیگر"]
            }
        return {
            "messages": [AIMessage(content="لطفاً برای پیگیری سفارش، ابتدا **شماره سفارش** ۵ رقمی خود را ارسال کنید.")],
            "quick_replies": ["راهنمای پیگیری سفارش"]
        }
    else:
        order_info = KajalMarketService.get_order_details(state.get("order_id"))
        return {
            "messages": [AIMessage(content=f"📦 **وضعیت سفارش شما ({state.get('order_id')}):**\n- وضعیت: {order_info['status']}\n- اقلام: {order_info['items']}")],
            "quick_replies": ["مشاهده محصولات پرفروش"]
        }

def product_search_node(state: AgentState):
    matched = KajalMarketService.fetch_products(state["user_query"])
    if matched:
        return {
            "messages": [AIMessage(content="محصولات مرتبط با جستجوی شما در کژال مارکت:")],
            "products": matched,
            "quick_replies": ["مشاوره خرید جهیزیه", "شرایط ارسال و گارانتی"]
        }
    return {
        "messages": [AIMessage(content="محصول دقیقی با این مشخصات پیدا نکردم. می‌توانید دسته‌بندی‌های دیگر را بررسی کنید:")],
        "quick_replies": ["سرویس قابلمه", "زودپز", "لوازم برقی آشپزخانه"]
    }

def faq_node(state: AgentState):
    return {
        "messages": [AIMessage(content="ℹ️ **راهنمای کژال مارکت:**\n- **ارسال:** تهران با پیک و شهرستان با پست پیشتاز.\n- **مرجوعی:** تا ۷ روز ضمانت بازگشت کالا.\n- **پشتیبانی:** پاسخگویی در ساعات اداری.")],
        "quick_replies": ["پیگیری سفارش", "راهنمای خرید محصول"]
    }

def consultation_node(state: AgentState):
    available = [p for p in KajalMarketService.fetch_products() if p["stock"] == "موجود"]
    catalog = "\n".join([f"- {p['name']} ({p['price']})" for p in available])
    prompt = f"تو مشاور فروش لوازم آشپزخانه در کژال مارکت هستی. بر اساس لیست زیر خیلی کوتاه و مفید راهنمایی کن (نیازی به نوشتن لینک نیست چون کارت محصول نمایش داده می‌شود):\n{catalog}"
    ai_res = llm.invoke([{"role": "system", "content": prompt}] + state["messages"][-4:])
    return {
        "messages": [ai_res],
        "products": available[:2],
        "quick_replies": ["مقایسه قیمت‌ها", "شرایط پرداخت"]
    }

def general_node(state: AgentState):
    return {
        "messages": [AIMessage(content="سلام! به پشتیبانی هوشمند **کژال مارکت** خوش آمدید. چطور می‌توانم در خرید لوازم آشپزخانه یا پیگیری سفارشات کمکتان کنم؟")],
        "quick_replies": ["📦 پیگیری وضعیت سفارش", "💡 مشاوره خرید لوازم آشپزخانه", "🚚 شرایط ارسال و مرجوعی"]
    }

# ==========================================
# 3. ساخت گراف LangGraph
# ==========================================
workflow = StateGraph(AgentState)
workflow.add_node("router", classify_intent)
workflow.add_node("guardrail", guardrail_node)
workflow.add_node("order_status", order_status_node)
workflow.add_node("product_search", product_search_node)
workflow.add_node("faq", faq_node)
workflow.add_node("consultation", consultation_node)
workflow.add_node("general", general_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges("router", lambda s: s["intent"], {
    "order_status": "order_status",
    "product_search": "product_search",
    "faq": "faq",
    "consultation": "consultation",
    "general": "general",
    "out_of_scope": "guardrail"
})
for n in ["guardrail", "order_status", "product_search", "faq", "consultation", "general"]:
    workflow.add_edge(n, END)

memory = MemorySaver()
langgraph_app = workflow.compile(checkpointer=memory)

# ==========================================
# 4. تنظیمات FastAPI
# ==========================================
app = FastAPI(title="Kajal Market API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # در پروداکشن دامنه سایت خود را قرار دهید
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

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        config = {"configurable": {"thread_id": req.session_id}}
        result = langgraph_app.invoke(
            {"messages": [HumanMessage(content=req.message)]}, 
            config=config
        )
        return ChatResponse(
            reply=result["messages"][-1].content,
            intent=result.get("intent", "unknown"),
            products=result.get("products", []),
            quick_replies=result.get("quick_replies", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
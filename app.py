"""
福官官文创内容智能生成 Agent
Streamlit + OpenAI 兼容大模型（DeepSeek）的四节点内容工作流。

设计要点：
- API Key 只在服务端（secrets.toml / 环境变量）读取，绝不出现在界面上
- 四步依次执行，任一步可单独重跑，结果全部保存在 session 中
- 品牌设定与平台风格会注入到每个节点的 Prompt
"""

import html
import time
from datetime import datetime

import streamlit as st
from openai import OpenAI


# ============================================================
# 异常与模型调用
# ============================================================

MAX_RETRIES = 3
REQUEST_TIMEOUT = 90

TRANSIENT_HINTS = ("timeout", "timed out", "connect", "429", "500", "502", "503", "504", "overload")


class LLMError(Exception):
    """面向界面的友好错误，内部已转为中文提示。"""


def friendly_error(err: Exception) -> str:
    """把各类接口异常翻译成运营同学能看懂的话。"""
    text = str(err)
    low = text.lower()
    if "401" in text or "invalid_api_key" in low or "authentication" in low:
        return "API Key 无效或已过期，请检查服务端配置。"
    if "402" in text or "insufficient balance" in low or "quota" in low:
        return "模型账户额度不足，请充值后重试。"
    if "429" in text or "rate limit" in low:
        return "请求过于频繁，请稍等 10 秒再试。"
    if "timeout" in low or "timed out" in low:
        return "模型响应超时，请检查网络后重试。"
    if "connect" in low:
        return "无法连接模型服务，请检查网络后重试。"
    return f"生成失败：{text[:120]}"


def is_transient(err: Exception) -> bool:
    low = str(err).lower()
    return any(hint in low for hint in TRANSIENT_HINTS)


@st.cache_resource(show_spinner=False)
def get_llm_client(api_key: str, base_url: str) -> OpenAI:
    """创建 OpenAI 兼容客户端（按配置缓存，避免重复握手）。"""
    return OpenAI(api_key=api_key, base_url=base_url)


def call_llm(client: OpenAI, model: str, system_prompt: str, user_prompt: str) -> str:
    """带重试与超时保护的大模型调用。"""
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.85,
                timeout=REQUEST_TIMEOUT,
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise LLMError("模型返回内容为空，请重试。")
            return text
        except LLMError:
            raise
        except Exception as e:
            last_err = e
            if not is_transient(e) or attempt == MAX_RETRIES - 1:
                raise LLMError(friendly_error(e)) from e
            time.sleep(1.2 * (attempt + 1))
    raise LLMError(friendly_error(last_err)) if last_err else LLMError("生成失败，请重试。")


# ============================================================
# 品牌设定与平台规范
# ============================================================

def build_brand_profile(categories: list[str], audience: str, tone: str, price: str) -> str:
    """把侧边栏的品牌设定拼成可注入 Prompt 的文本块。"""
    cats = "、".join(categories) if categories else "工艺美术品、出版物、IP 衍生内容"
    return (
        "【品牌档案】\n"
        "品牌：福官官，深圳文化创意公司\n"
        f"品类重心：{cats}\n"
        f"目标客群：{audience}\n"
        f"价格带：{price}\n"
        f"语气偏好：{tone}\n"
        "品牌调性：东方美学 × 城市记忆 × 手作温度；讲工艺细节，不讲空泛概念；"
        "尊重传统文化，但不做老气的国风堆砌。\n"
    )


PLATFORM_SPECS = {
    "小红书": (
        "平台：小红书笔记。\n"
        "1. 开头 1-2 句必须抓注意力，可用短句 + 情绪词，但不能标题党造假；\n"
        "2. 正文每段 2-3 句，以短句为主，长句拆开，段落之间留白；\n"
        "3. emoji 适量：每段 1-2 个，全文 5-8 个，从 ✨ 🎁 📚 🏮 🖋️ 🌿 中挑选，不要堆砌；\n"
        "4. 结尾加一句引导互动的话（提问或邀请分享），然后另起一行放 3-5 个话题标签。"
    ),
    "抖音": (
        "平台：抖音口播文案（30-45 秒，250-350 字）。\n"
        "1. 前 3 秒必须是钩子，用一句反常识提问或强场景抓住注意力；\n"
        "2. 全篇口语化、短句为主，像对着镜头说话，不用书面语和复杂从句；\n"
        "3. 不要出现 emoji，改成用括号标注动作或语气，如（停顿）(举起来看)；\n"
        "4. 结尾一句引导关注或评论，并给出 3-5 个话题标签。"
    ),
    "公众号": (
        "平台：微信公众号推文。\n"
        "1. 先给一句可作为导语的短句，再进入正文，段落之间逻辑连贯；\n"
        "2. 段落稍长，允许完整叙述，注重节奏与情绪递进，不要碎片化；\n"
        "3. 不使用 emoji 表情，保持克制、有质感的书面表达；\n"
        "4. 结尾做情感收束，不加话题标签。"
    ),
}


def build_system_prompt(node: str, brand_profile: str, platform: str) -> str:
    """组装节点 System Prompt：品牌档案 + 节点职责 + 平台规范。"""
    specs = PLATFORM_SPECS[platform]

    if node == "topic":
        role = (
            "你是文创品牌「福官官」的资深新媒体运营，擅长小红书 / 抖音的爆款选题。\n"
            "任务：围绕用户给出的产品关键词，写出 3 个用于投放测试的种草标题。\n"
            "要求：\n"
            "1. 每条不超过 20 字，必须带情绪钩子（好奇、稀缺、共鸣、反差，各选其一）；\n"
            "2. 至少包含一个具体细节（城市地标、使用动作、时间点、材质等），要让人有画面；\n"
            "3. 三条风格必须拉开差距：一条情绪共鸣型、一条场景种草型、一条稀缺收藏型；\n"
            "4. 贴合品牌档案里的品类、客群与价格带，不要写出不符合定位的表达；\n"
            "5. 不用「绝绝子」「YYDS」这类过时烂梗，不加书名号，不用引号包裹。\n"
            "输出格式：严格三行，每行以「1. 」「2. 」「3. 」开头，只输出标题本身，不要解释。"
        )
        return f"{brand_profile}\n{role}"

    if node == "outline":
        role = (
            "你是服务文创品牌「福官官」的文案策划。\n"
            "任务：基于选定的标题，为该文创产品写一篇种草笔记大纲，供后续扩写使用。\n"
            "结构（严格三段）：\n"
            "① 产品故事 / 设计灵感：设计缘起、材质工艺、文化符号来源，120 字以内；\n"
            "② 使用场景：写 2 个可代入的具体场景（何时、何地、和谁、做什么动作），每个 60 字以内；\n"
            "③ 购买理由 / 情感价值：列出 3 条理由，说清「为什么值得买给自己」或「为什么适合送人」，"
            "理由要贴合客群与价格带。\n"
            "要求：条目化输出并标注序号，信息具体（写清材质、工艺、图案、尺寸感），"
            "只输出大纲，不要写正文，不要开场白和总结。"
        )
        return f"{brand_profile}\n{role}"

    if node == "expand":
        role = (
            "你是资深文案撰稿人，为文创品牌「福官官」撰写种草笔记正文。\n"
            "任务：严格按照给定大纲，扩写成 500-600 字正文。\n"
            "写作要求：\n"
            "1. 有画面感：多写具体动作、材质触感、光线与声音，少用抽象形容词；\n"
            "2. 有温度：像朋友私下分享，不用营销腔，不堆砌华丽辞藻；\n"
            "3. 体现「质感」与「心意」：讲清工艺细节，以及送人时的那份情绪价值；\n"
            "4. 段落与大纲三段一一对应，自然过渡，不要出现「首先 / 其次 / 最后」；\n"
            "5. 不写标题，不加话题标签，不写「点击购买」这类硬广。\n"
            "输出：直接给出正文。"
        )
        return f"{brand_profile}\n{role}"

    role = (
        "你是内容平台的爆款笔记操盘手，擅长把普通文案改写成高互动内容。\n"
        "任务：把正文改写成目标平台可发布的内容，同时保持「福官官」的品牌调性。\n"
        f"{specs}\n"
        "通用要求：\n"
        "1. 保留原文关键信息（材质、工艺、场景、理由），不得新增原文没有的事实；\n"
        "2. 语气与品牌档案一致，不要写成通用电商文案。\n"
        "输出：直接给出可发布的内容，不要任何解释或前后缀。"
    )
    return f"{brand_profile}\n{role}"


# ============================================================
# 四个 Agent 节点
# ============================================================

def agent_topic(client: OpenAI, model: str, keyword: str, brand_profile: str, platform: str) -> str:
    """步骤一：选题 Agent，生成 3 个种草标题。"""
    return call_llm(
        client, model,
        build_system_prompt("topic", brand_profile, platform),
        f"产品/主题关键词：{keyword}",
    )


def agent_outline(client: OpenAI, model: str, title: str, brand_profile: str, platform: str) -> str:
    """步骤二：大纲 Agent，基于选定的标题生成三段式大纲。"""
    return call_llm(
        client, model,
        build_system_prompt("outline", brand_profile, platform),
        f"选定标题：{title}",
    )


def agent_expand(client: OpenAI, model: str, outline: str, brand_profile: str, platform: str) -> str:
    """步骤三：扩写 Agent，将大纲扩写为 500-600 字正文。"""
    return call_llm(
        client, model,
        build_system_prompt("expand", brand_profile, platform),
        f"大纲内容：\n{outline}",
    )


def agent_polish(client: OpenAI, model: str, content: str, brand_profile: str, platform: str) -> str:
    """步骤四：润色 Agent，按目标平台改写定稿。"""
    return call_llm(
        client, model,
        build_system_prompt("polish", brand_profile, platform),
        f"正文内容：\n{content}",
    )


# ============================================================
# 文本处理工具
# ============================================================

def split_titles(titles_text: str) -> list[str]:
    """把标题列表文本拆成条目。"""
    items = []
    for line in titles_text.splitlines():
        line = line.strip().lstrip("-•·*").strip()
        if not line:
            continue
        for prefix in ("1.", "2.", "3.", "1、", "2、", "3、", "1）", "2）", "3）", "1)", "2)", "3)"):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        items.append(line.replace("*", "").replace("标题：", "").strip())
    return items or [titles_text.strip()]


def first_title(titles_text: str) -> str:
    """取第一个标题，作为自动流程的输入。"""
    return split_titles(titles_text)[0]


def get_secret(key: str, default: str = "") -> str:
    """从 secrets 或环境变量读取服务端配置。"""
    try:
        value = st.secrets.get(key, "")
        if value:
            return str(value)
    except Exception:
        pass
    return default


def sanitize_filename(name: str) -> str:
    """去掉文件名里的非法字符。"""
    for ch in '\\/:*?"<>|\n\r\t':
        name = name.replace(ch, "")
    return name[:40] or "福官官种草笔记"


def render_text(text: str, css_class: str = "prose") -> None:
    """保留换行、转义 HTML 的文本渲染。"""
    safe = html.escape(text).replace("\n", "<br>")
    st.markdown(f'<div class="{css_class}">{safe}</div>', unsafe_allow_html=True)


def step_header(index: str, title: str, desc: str, elapsed: float | None = None) -> None:
    """步骤卡片头部。"""
    meta = f'<span class="step-time">{elapsed:.1f}s</span>' if elapsed else ""
    st.markdown(
        f'<div class="step-head"><span class="step-no">{index}</span>'
        f'<div class="step-text"><div class="step-title">{title}{meta}</div>'
        f'<div class="step-desc">{desc}</div></div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 会话状态
# ============================================================

# ------------------------------------------------------------
# 产品库：按福官官经营范围（工艺美术品 / 文具 / 出版物 / IP 衍生）
# 与深圳本地文化元素预设，选中后自动填充关键词与品牌设定
# ------------------------------------------------------------
CATEGORY_OPTIONS = ["书签", "冰箱贴", "笔记本", "文创礼盒", "出版物", "IP 周边"]
TONE_OPTIONS = ["温柔叙事", "俏皮活泼", "克制高级", "热血国潮"]
PRICE_OPTIONS = ["30 元以下", "30-80 元", "80-200 元", "200 元以上"]
DEFAULT_AUDIENCE = "25-35 岁都市女性、送礼人群、文创爱好者"

PRODUCT_PRESETS = {
    "深圳地标黄铜书签 · 城市限定": {
        "keyword": "深圳地标黄铜书签·城市限定",
        "categories": ["书签", "文创礼盒"],
        "audience": "22-35 岁深圳本地年轻人、来深游客、买城市手信的送礼人群",
        "tone": "温柔叙事",
        "price": "30-80 元",
    },
    "大鹏所城纹样金属冰箱贴": {
        "keyword": "大鹏所城纹样金属冰箱贴",
        "categories": ["冰箱贴"],
        "audience": "18-30 岁年轻游客、冰箱贴收藏爱好者",
        "tone": "俏皮活泼",
        "price": "30 元以下",
    },
    "客家围屋布面手账本": {
        "keyword": "客家围屋布面手账本",
        "categories": ["笔记本"],
        "audience": "25-40 岁手账爱好者、深圳本地文艺青年",
        "tone": "克制高级",
        "price": "30-80 元",
    },
    "《深圳记忆》城市影像画册": {
        "keyword": "《深圳记忆》城市影像画册",
        "categories": ["出版物"],
        "audience": "30-50 岁文化爱好者、商务送礼与企业采购",
        "tone": "克制高级",
        "price": "80-200 元",
    },
    "福官官 IP 公仔盲盒": {
        "keyword": "福官官 IP 公仔盲盒",
        "categories": ["IP 周边"],
        "audience": "18-28 岁 Z 世代潮玩玩家、IP 粉丝",
        "tone": "俏皮活泼",
        "price": "30-80 元",
    },
    "特区精神非遗工艺商务礼盒": {
        "keyword": "特区精神非遗工艺商务礼盒",
        "categories": ["文创礼盒"],
        "audience": "企业采购、政务接待、商务送礼负责人",
        "tone": "克制高级",
        "price": "200 元以上",
    },
}


def init_state() -> None:
    """初始化所有跨交互保留的状态。"""
    st.session_state.setdefault("data", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("rev", 0)
    st.session_state.setdefault("_preset_name", list(PRODUCT_PRESETS)[0])
    st.session_state.setdefault("kw", list(PRODUCT_PRESETS.values())[0]["keyword"])


def has_result() -> bool:
    data = st.session_state.get("data")
    return bool(data and data.get("final"))


# ============================================================
# 工作流执行
# ============================================================

def run_all(client, model, keyword, brand_profile, platform) -> None:
    """从关键词跑完整四步。"""
    timings: dict[str, float] = {}
    with st.status("正在执行创作工作流…", expanded=True) as status:
        t0 = time.perf_counter()
        st.write("① 选题 Agent · 策划 3 个种草标题")
        titles = agent_topic(client, model, keyword, brand_profile, platform)
        timings["topic"] = time.perf_counter() - t0
        title = first_title(titles)

        t0 = time.perf_counter()
        st.write(f"② 大纲 Agent · 基于「{title}」生成三段式大纲")
        outline = agent_outline(client, model, title, brand_profile, platform)
        timings["outline"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        st.write("③ 扩写 Agent · 扩写为 500-600 字正文")
        content = agent_expand(client, model, outline, brand_profile, platform)
        timings["expand"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        st.write(f"④ 润色 Agent · 改写为{platform}风格")
        final = agent_polish(client, model, content, brand_profile, platform)
        timings["polish"] = time.perf_counter() - t0

        status.update(label="✅ 创作完成", state="complete", expanded=False)

    st.session_state.data = {
        "keyword": keyword,
        "platform": platform,
        "titles": titles,
        "title": title,
        "outline": outline,
        "content": content,
        "final": final,
        "timings": timings,
        "model": model,
    }
    st.session_state.rev += 1
    push_history()


def rerun_downstream(client, model, data, title, brand_profile) -> None:
    """换标题后重跑 ②③④。"""
    platform = data["platform"]
    timings = data["timings"]
    with st.status("正在按新标题重新生成…", expanded=True) as status:
        t0 = time.perf_counter()
        st.write(f"② 大纲 Agent · 「{title}」")
        data["outline"] = agent_outline(client, model, title, brand_profile, platform)
        timings["outline"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        st.write("③ 扩写 Agent · 生成正文")
        data["content"] = agent_expand(client, model, data["outline"], brand_profile, platform)
        timings["expand"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        st.write(f"④ 润色 Agent · 改写为{platform}风格")
        data["final"] = agent_polish(client, model, data["content"], brand_profile, platform)
        timings["polish"] = time.perf_counter() - t0

        status.update(label="✅ 已按新标题重新生成", state="complete", expanded=False)

    data["title"] = title
    st.session_state.data = data
    st.session_state.rev += 1
    push_history()


def rerun_step(client, model, data, step, brand_profile) -> None:
    """单独重跑某一步。"""
    platform = data["platform"]
    timings = data["timings"]
    with st.status(f"正在重跑 步骤{step}…", expanded=True) as status:
        t0 = time.perf_counter()
        if step == "02":
            data["outline"] = agent_outline(client, model, data["title"], brand_profile, platform)
            timings["outline"] = time.perf_counter() - t0
        elif step == "03":
            data["content"] = agent_expand(client, model, data["outline"], brand_profile, platform)
            timings["expand"] = time.perf_counter() - t0
        else:
            data["final"] = agent_polish(client, model, data["content"], brand_profile, platform)
            timings["polish"] = time.perf_counter() - t0
            data["platform"] = platform
        status.update(label=f"✅ 步骤 {step} 已重跑", state="complete", expanded=False)
    st.session_state.data = data
    st.session_state.rev += 1
    push_history()


def push_history() -> None:
    """记录一次完整结果，供侧边栏快速回看。"""
    data = st.session_state.data
    if not data:
        return
    history = st.session_state.history
    history.insert(0, {
        "time": datetime.now().strftime("%H:%M"),
        "keyword": data["keyword"],
        "platform": data["platform"],
        "title": data["title"],
        "final": data["final"],
        "outline": data["outline"],
        "content": data["content"],
        "titles": data["titles"],
        "timings": data["timings"],
    })
    del history[5:]


# ============================================================
# 页面样式
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@500;700&display=swap');

:root{
  --brand:#9E2B25;
  --brand-soft:#B9553F;
  --gold:#C9A063;
  --ink:#2E241C;
  --muted:#8C7B69;
  --line:#EDE0CF;
  --bg:#FAF6F0;
}

.stApp{background:var(--bg);}
html, body, [class*="css"]{
  font-family:"PingFang SC","Microsoft YaHei",-apple-system,sans-serif;
  color:var(--ink);
}
.block-container{padding-top:2.4rem;max-width:1060px;}
#MainMenu, footer{visibility:hidden;}

/* ---------- 顶部 Banner ---------- */
.hero{
  position:relative;overflow:hidden;padding:40px 44px;border-radius:20px;margin-bottom:26px;
  background:linear-gradient(132deg,#8C1F1A 0%,#A83329 48%,#C2703C 100%);
  box-shadow:0 22px 48px -24px rgba(140,31,26,.65);
}
.hero:after{
  content:"";position:absolute;right:-70px;top:-80px;width:280px;height:280px;border-radius:50%;
  background:radial-gradient(circle,rgba(255,236,205,.22),transparent 68%);
}
.hero:before{
  content:"";position:absolute;left:-40px;bottom:-90px;width:200px;height:200px;border-radius:50%;
  border:1px solid rgba(255,236,205,.18);
}
.hero-badge{
  display:inline-block;font-size:11.5px;letter-spacing:2.5px;color:#F7E2C4;
  border:1px solid rgba(247,226,196,.42);border-radius:999px;padding:5px 15px;margin-bottom:18px;
}
.hero h1{
  font-family:"Noto Serif SC",serif;font-weight:700;font-size:33px;line-height:1.35;
  color:#FFF8F0;margin:0 0 12px;letter-spacing:1.5px;
}
.hero p{margin:0;color:#F0D6BC;font-size:13.5px;letter-spacing:.6px;}
.hero p span{margin:0 7px;opacity:.55;}

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"]{background:#FFFCF8;border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container{padding-top:1.6rem;}
.side-brand{font-family:"Noto Serif SC",serif;font-size:19px;font-weight:700;color:var(--brand);
  letter-spacing:2px;margin-bottom:4px;}
.side-sub{font-size:11.5px;color:var(--muted);letter-spacing:1.5px;margin-bottom:18px;}
.side-flow{font-size:12.5px;color:var(--muted);line-height:2;}
.side-flow b{color:var(--brand);font-weight:600;}

/* 模型状态徽标 */
.model-card{
  display:flex;align-items:center;gap:9px;padding:10px 13px;border-radius:11px;
  background:#F6F9F4;border:1px solid #DCE9D6;font-size:12.5px;color:#3F5A38;margin-bottom:14px;
}
.dot{width:7px;height:7px;border-radius:50%;background:#4C9A3F;box-shadow:0 0 0 3px rgba(76,154,63,.14);}
.model-card b{font-weight:600;}

/* ---------- 输入控件 ---------- */
.stTextInput input, .stTextArea textarea{
  border-radius:10px!important;border:1px solid var(--line)!important;
  background:#fff!important;font-size:14.5px!important;color:var(--ink)!important;
}
.stTextInput input:focus, .stTextArea textarea:focus{
  border-color:var(--brand-soft)!important;box-shadow:0 0 0 3px rgba(158,43,37,.09)!important;
}
.stTextArea textarea{line-height:1.9!important;}

/* ---------- 主按钮 ---------- */
.stButton>button{
  width:100%;border:none;border-radius:12px;padding:.78rem 1rem;font-size:16px;font-weight:600;
  color:#FFF8F0!important;background:linear-gradient(135deg,#9E2B25,#B9553F)!important;
  box-shadow:0 14px 28px -16px rgba(158,43,37,.85);transition:all .18s ease;
}
.stButton>button:hover{transform:translateY(-1px);filter:brightness(1.06);}
.stButton>button:focus{outline:none!important;}

/* 次级按钮（重跑 / 继续） */
.stButton>button[kind="secondary"]{
  background:#fff!important;color:var(--brand)!important;border:1px solid #E7D6C2!important;
  box-shadow:none;font-size:13.5px!important;padding:.55rem 1rem!important;
}
.stButton>button[kind="secondary"]:hover{background:#FDF6F0!important;border-color:var(--brand-soft)!important;}

/* ---------- 结果卡片 ---------- */
[data-testid="stVerticalBlockBorderWrapper"]{
  border:1px solid var(--line)!important;border-radius:16px!important;
  background:#fff!important;box-shadow:0 10px 26px -22px rgba(46,36,28,.55);
}
.step-head{display:flex;gap:14px;align-items:flex-start;margin-bottom:14px;}
.step-no{
  flex:0 0 36px;width:36px;height:36px;border-radius:11px;
  display:flex;align-items:center;justify-content:center;
  font-family:"Noto Serif SC",serif;font-size:14px;font-weight:700;color:#FFF6EA;
  background:linear-gradient(135deg,#9E2B25,#C2703C);
}
.step-text{flex:1;}
.step-title{font-size:16px;font-weight:700;color:var(--ink);line-height:1.35;letter-spacing:.5px;}
.step-desc{font-size:12.5px;color:var(--muted);margin-top:3px;letter-spacing:.3px;}
.step-time{
  font-size:11px;color:#A08A72;font-weight:400;margin-left:9px;
  background:#F7F0E7;border-radius:6px;padding:2px 7px;letter-spacing:.3px;
}

/* ---------- 正文 ---------- */
.prose{white-space:pre-wrap;font-size:15px;line-height:2;color:#3A2F26;letter-spacing:.3px;}

/* ---------- 标题选择 ---------- */
.hint{
  margin-top:12px;padding:10px 14px;border-radius:10px;font-size:13px;
  color:#8A4A2E;background:#FBF0E4;border-left:3px solid var(--gold);
}

/* ---------- 下载按钮 ---------- */
.stDownloadButton>button{
  width:100%;border-radius:10px!important;border:1px solid var(--line)!important;
  background:#fff!important;color:var(--brand)!important;font-size:13.5px!important;
  font-weight:600!important;
}
.stDownloadButton>button:hover{border-color:var(--brand-soft)!important;background:#FDF6F0!important;}

/* ---------- 提示信息 ---------- */
[data-testid="stAlert"]{border-radius:12px;}

/* ---------- 空态引导 ---------- */
.empty-title{font-family:"Noto Serif SC",serif;font-size:17px;font-weight:700;color:var(--ink);
  letter-spacing:.5px;margin-bottom:8px;}
.empty-desc{font-size:13.5px;line-height:1.9;color:var(--muted);max-width:560px;}
.empty-chips{margin-top:18px;display:flex;gap:10px;flex-wrap:wrap;}
.empty-chips span{
  font-size:12.5px;color:var(--brand);background:#FBF0E4;
  border:1px solid #F0DFC9;border-radius:999px;padding:5px 14px;letter-spacing:.5px;
}

/* ---------- 历史 ---------- */
.hist-item{font-size:12.5px;color:var(--muted);line-height:1.9;padding:6px 0;border-bottom:1px dashed #F0E4D5;}
.hist-item b{color:var(--ink);font-weight:600;}

/* ---------- 移动端 ---------- */
@media (max-width: 640px){
  .block-container{padding-top:1rem;padding-left:.9rem;padding-right:.9rem;}
  .hero{padding:26px 22px;border-radius:16px;}
  .hero h1{font-size:22px;letter-spacing:.5px;}
  .hero p{font-size:12px;line-height:1.8;}
  .step-no{flex-basis:30px;width:30px;height:30px;font-size:12.5px;border-radius:9px;}
  .step-title{font-size:15px;}
  .prose{font-size:14.5px;line-height:1.95;}
}
</style>
"""


# ============================================================
# 页面配置
# ============================================================

st.set_page_config(
    page_title="福官官文创内容智能生成 Agent",
    page_icon="🏮",
    layout="wide",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_state()

# 服务端配置（不暴露给使用者）
API_KEY = get_secret("API_KEY")
BASE_URL = get_secret("BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = get_secret("MODEL_NAME", "deepseek-chat")
ACCESS_CODE = get_secret("ACCESS_CODE")  # 可选：设置后访问需输入口令

# ---------- 可选访问口令 ----------
if ACCESS_CODE and not st.session_state.get("auth_ok"):
    st.markdown(
        '<div class="hero" style="padding:28px 32px">'
        '<div class="hero-badge">SHENZHEN · 文化创意</div>'
        '<h1>福官官文创内容智能生成 Agent</h1>'
        '<p>内部体验版 · 请输入访问口令</p></div>',
        unsafe_allow_html=True,
    )
    with st.form("gate_form"):
        code = st.text_input("访问口令", type="password", placeholder="请输入口令")
        submitted = st.form_submit_button("进入", type="primary", use_container_width=True)
    if submitted:
        if code.strip() == ACCESS_CODE.strip():
            st.session_state.auth_ok = True
            st.rerun()
        else:
            st.error("口令不正确，请重新输入。")
    st.stop()

# 顶部 Banner
st.markdown(
    """
    <div class="hero">
      <div class="hero-badge">SHENZHEN · 文化创意</div>
      <h1>福官官文创内容智能生成 Agent</h1>
      <p>工艺美术品<span>·</span>出版物<span>·</span>IP 衍生内容<span>·</span>四步生成可发布文案</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown('<div class="side-brand">福官官</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">文创内容智能生成 Agent</div>', unsafe_allow_html=True)

    connected = bool(API_KEY)
    st.markdown(
        f'<div class="model-card"><span class="dot"></span>'
        f'<span>{"<b>已连接</b> · " + html.escape(MODEL_NAME) if connected else "模型未配置，请联系管理员"}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### 🎨 品牌设定")
    preset_names = ["手动输入"] + list(PRODUCT_PRESETS)
    if st.session_state.get("_preset_name") not in preset_names:
        st.session_state["_preset_name"] = preset_names[1]
    chosen = st.selectbox(
        "产品库（福官官在售）",
        preset_names,
        key="_preset_name",
        help="选中产品后自动填充关键词与下方设定，可再手动微调",
    )
    preset = PRODUCT_PRESETS.get(chosen, {})
    if chosen != "手动输入" and st.session_state.get("_preset_applied") != chosen:
        st.session_state["kw"] = preset["keyword"]
        st.session_state["cat"] = preset["categories"]
        st.session_state["aud"] = preset["audience"]
        st.session_state["tone"] = preset["tone"]
        st.session_state["price"] = preset["price"]
        st.session_state["_preset_applied"] = chosen

    st.session_state.setdefault("cat", ["书签", "文创礼盒"])
    st.session_state.setdefault("aud", DEFAULT_AUDIENCE)
    categories = st.multiselect(
        "品类重心",
        CATEGORY_OPTIONS,
        key="cat",
        help="决定文案里出现哪些品类细节",
    )
    audience = st.text_input("目标客群", key="aud")
    tone = st.selectbox("语气偏好", TONE_OPTIONS, key="tone")
    price = st.selectbox("价格带", PRICE_OPTIONS, key="price")

    st.divider()
    st.markdown("#### 🧭 工作流")
    st.markdown(
        '<div class="side-flow">'
        '<b>①</b> 选题 · 3 个种草标题<br>'
        '<b>②</b> 大纲 · 三段式结构<br>'
        '<b>③</b> 扩写 · 500-600 字<br>'
        '<b>④</b> 润色 · 平台风格定稿'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        st.divider()
        st.markdown("#### 🕘 最近生成")
        for item in st.session_state.history:
            st.markdown(
                f'<div class="hist-item">{item["time"]} · {html.escape(item["platform"])}<br>'
                f'<b>{html.escape(item["title"])}</b></div>',
                unsafe_allow_html=True,
            )

BRAND_PROFILE = build_brand_profile(categories, audience, tone, price)


# ============================================================
# 主界面
# ============================================================

with st.container(border=True):
    st.markdown("##### ✍️ 输入产品 / 主题关键词")
    keyword = st.text_input(
        "关键词",
        key="kw",
        label_visibility="collapsed",
        placeholder="例如：深圳地标黄铜书签·城市限定",
    )
    platform = st.segmented_control(
        "发布平台", ["小红书", "抖音", "公众号"], default="小红书", key="platform"
    ) or "小红书"
    clicked = st.button("🚀 开始生成", type="primary", use_container_width=True)

# ---------- 触发完整生成 ----------
if clicked:
    if not connected:
        st.error("服务端未配置模型 API Key，请联系管理员。")
    elif not keyword.strip():
        st.error("请先输入产品 / 主题关键词。")
    else:
        client = get_llm_client(API_KEY, BASE_URL)
        try:
            run_all(client, MODEL_NAME, keyword.strip(), BRAND_PROFILE, platform)
        except LLMError as e:
            st.error(str(e))
            st.caption("已自动重试 3 次仍失败，可稍后再试或换一个关键词。")
        else:
            st.toast("创作完成 🎉")

data = st.session_state.data

# ---------- 结果区 ----------
if not data:
    with st.container(border=True):
        st.markdown(
            '<div class="empty-title">四步生成一篇可直接发布的文案</div>'
            '<div class="empty-desc">输入关键词后点击「开始生成」，'
            '选题、大纲、扩写、润色四个节点会依次执行；'
            '生成后可以换标题、单独重跑某一步，直到满意为止。</div>'
            '<div class="empty-chips">'
            '<span>① 选题</span><span>② 大纲</span><span>③ 扩写</span><span>④ 润色</span>'
            '</div>',
            unsafe_allow_html=True,
        )
else:
    timings = data.get("timings", {})
    titles = split_titles(data["titles"])

    # ---------- 步骤一：选题 ----------
    with st.container(border=True):
        step_header("01", "选题 Agent", f"为「{data['keyword']}」策划 3 个种草标题",
                    timings.get("topic"))
        default_idx = titles.index(data["title"]) if data["title"] in titles else 0
        choice = st.radio(
            "选择标题",
            options=list(range(len(titles))),
            index=default_idx,
            format_func=lambda i: titles[i],
            label_visibility="collapsed",
            key=f"title_choice_{data['title']}",
        )
        if titles[choice] != data["title"]:
            st.markdown(
                f'<div class="hint">已选择新标题，点击下方按钮重跑 ②③④ 生成对应文案</div>',
                unsafe_allow_html=True,
            )
            if st.button("用这条标题继续生成 →", key="use_title", type="secondary",
                         use_container_width=True):
                client = get_llm_client(API_KEY, BASE_URL)
                try:
                    rerun_downstream(client, MODEL_NAME, data, titles[choice], BRAND_PROFILE)
                except LLMError as e:
                    st.error(str(e))
                else:
                    st.rerun()

    # ---------- 步骤二：大纲 ----------
    with st.container(border=True):
        step_header("02", "大纲 Agent", "产品故事 · 使用场景 · 购买理由", timings.get("outline"))
        render_text(data["outline"])
        if st.button("重跑本步", key="re_02", type="secondary"):
            client = get_llm_client(API_KEY, BASE_URL)
            try:
                rerun_step(client, MODEL_NAME, data, "02", BRAND_PROFILE)
            except LLMError as e:
                st.error(str(e))
            else:
                st.rerun()

    # ---------- 步骤三：扩写 ----------
    with st.container(border=True):
        step_header("03", "扩写 Agent", "扩写为 500-600 字种草笔记正文", timings.get("expand"))
        render_text(data["content"])
        st.caption(f"正文约 {len(data['content'])} 字")
        if st.button("重跑本步", key="re_03", type="secondary"):
            client = get_llm_client(API_KEY, BASE_URL)
            try:
                rerun_step(client, MODEL_NAME, data, "03", BRAND_PROFILE)
            except LLMError as e:
                st.error(str(e))
            else:
                st.rerun()

    # ---------- 步骤四：润色 ----------
    with st.container(border=True):
        step_header("04", "润色 Agent", f"{data['platform']}风格定稿", timings.get("polish"))

        if data["platform"] != platform:
            st.markdown(
                f'<div class="hint">平台已切换为「{platform}」，'
                f'当前定稿是「{data["platform"]}」版本，建议重跑本步。</div>',
                unsafe_allow_html=True,
            )

        full_note = f"{data['title']}\n\n{data['final']}"
        st.text_area(
            "最终成果",
            value=full_note,
            height=340,
            label_visibility="collapsed",
            key=f"final_edit_{st.session_state.rev}",
        )

        col_dl, col_re = st.columns([1, 1])
        with col_dl:
            st.download_button(
                "⬇️ 下载笔记",
                data=full_note,
                file_name=f"{sanitize_filename(data['title'])}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_re:
            if st.button("重跑本步", key="re_04", type="secondary", use_container_width=True):
                data["platform"] = platform
                client = get_llm_client(API_KEY, BASE_URL)
                try:
                    rerun_step(client, MODEL_NAME, data, "04", BRAND_PROFILE)
                except LLMError as e:
                    st.error(str(e))
                else:
                    st.rerun()

        total = sum(timings.values())
        st.caption(
            f"模型 {data.get('model', MODEL_NAME)} · 全流程 {total:.1f}s · "
            f"正文 {len(data['content'])} 字 · 定稿 {len(data['final'])} 字"
        )

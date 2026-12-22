#!/usr/bin/env python3
"""Async Tool Executor for PA-9B Live Server.

Real live public APIs (no API key, no CAPTCHA):
  - `check_weather` : Open-Meteo Geocoding + 3-day Forecast API (global CN/EN cities)
  - `web_search`    : Parallel Wikipedia Search/Extract API (zh/en) + Google News RSS search
    (also accepts aliases: `search_web`, `search_info`, `search_news`)

All other tools (`search_flights`, `check_stock`, `navigate_route`, `set_ac`,
`zone_climate_control`, `control_lights`, `set_reminder`, `book_restaurant`,
`send_email`, `bank_transfer`, `deploy_service`, and any arbitrary zero-shot tool)
run through a realistic async Mock Executor with domain-specific structured results
and non-blocking latency simulation.
"""
from __future__ import annotations

import asyncio
import html
import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Optional

USER_AGENT = "PA9B-Duplex-Live-Agent/1.0"

REAL_WEATHER_TOOLS = {"check_weather", "get_weather", "weather"}
REAL_SEARCH_TOOLS = {"web_search", "search_web", "search_info", "search_news"}
REAL_TOOLS = REAL_WEATHER_TOOLS | REAL_SEARCH_TOOLS
QUERY_TOOLS = REAL_TOOLS | {"search_flights", "check_stock", "navigate_route"}

TOOL_TIER_MAP: dict[str, str] = {
    "check_weather": "T0",
    "get_weather": "T0",
    "weather": "T0",
    "web_search": "T0",
    "search_web": "T0",
    "search_info": "T0",
    "search_news": "T0",
    "search_flights": "T0",
    "check_stock": "T0",
    "navigate_route": "T0",
    "set_ac": "T1",
    "zone_climate_control": "T1",
    "control_lights": "T1",
    "set_reminder": "T1",
    "book_restaurant": "T1",
    "book_flight": "T2",
    "send_email": "T2",
    "bank_transfer": "T2",
    "deploy_service": "T2",
}

TOOL_ID_PREFIX: dict[str, str] = {
    "check_weather": "W",
    "web_search": "Q",
    "search_web": "Q",
    "search_info": "Q",
    "search_flights": "F",
    "book_flight": "B",
    "check_stock": "S",
    "navigate_route": "N",
    "set_ac": "A",
    "zone_climate_control": "A",
    "control_lights": "L",
    "set_reminder": "R",
    "book_restaurant": "D",
    "send_email": "M",
    "bank_transfer": "P",
    "deploy_service": "U",
}

_GEO_CACHE: dict[str, dict[str, Any]] = {}


def default_tool_tier(tool_name: str) -> str:
    return TOOL_TIER_MAP.get((tool_name or "").strip().lower(), "T1")


def tool_id_prefix(tool_name: str) -> str:
    return TOOL_ID_PREFIX.get((tool_name or "").strip().lower(), "T")

WMO_ZH: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "浓毛毛雨",
    56: "冻毛毛雨",
    57: "浓冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "小冻雨",
    67: "大冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "小阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}

CITY_ALIASES: dict[str, str] = {
    "帝都": "北京",
    "魔都": "上海",
    "妖都": "广州",
    "鹏城": "深圳",
    "旧金山": "San Francisco",
    "纽约": "New York",
    "伦敦": "London",
    "东京": "Tokyo",
    "巴黎": "Paris",
    "洛杉矶": "Los Angeles",
    "新加坡": "Singapore",
}


def is_real_tool(tool_name: str) -> bool:
    return (tool_name or "").strip().lower() in REAL_TOOLS


def is_query_tool(tool_name: str) -> bool:
    return (tool_name or "").strip().lower() in QUERY_TOOLS


def tool_registry_info() -> dict[str, Any]:
    return {
        "real_tools": [
            {
                "tool_name": "check_weather",
                "aliases": ["get_weather", "weather"],
                "mode": "LIVE_API",
                "provider": "Open-Meteo Geocoding + Forecast API",
                "tier": "T0",
                "description": "真实联网查询全球城市实时天气与未来3天预报",
            },
            {
                "tool_name": "web_search",
                "aliases": ["search_web", "search_info", "search_news"],
                "mode": "LIVE_API",
                "provider": "Wikipedia API (zh/en) + Google News RSS",
                "tier": "T0",
                "description": "真实联网并发检索百科知识摘要与最新新闻资讯",
            },
        ],
        "mock_tools": [
            "search_flights",
            "book_flight",
            "check_stock",
            "navigate_route",
            "set_ac",
            "zone_climate_control",
            "control_lights",
            "set_reminder",
            "book_restaurant",
            "send_email",
            "bank_transfer",
            "deploy_service",
            "* (任意零样本自定义工具)",
        ],
    }


def _http_get_text(url: str, timeout: float = 7.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _has_cjk(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))


# ---------------------------------------------------------------------------
# 1. REAL LIVE WEATHER EXECUTOR (Open-Meteo Geocoding + Forecast)
# ---------------------------------------------------------------------------
def _exec_real_weather_sync(args: dict[str, Any]) -> dict[str, Any]:
    raw_city = str(args.get("city") or args.get("location") or args.get("place") or "上海").strip()
    raw_date = str(args.get("date") or args.get("day") or "今天").strip()
    q_city = CITY_ALIASES.get(raw_city, raw_city)

    candidates = [q_city]
    if len(q_city) >= 3 and q_city.endswith(("市", "区", "县")):
        candidates.append(q_city[:-1])

    hit = _GEO_CACHE.get(q_city)
    if hit is None:
        for cand in candidates:
            geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
                {"name": cand, "count": 3, "language": "zh" if _has_cjk(cand) else "en", "format": "json"}
            )
            geo = json.loads(_http_get_text(geo_url, timeout=6.0))
            results = geo.get("results") or []
            if results:
                hit = results[0]
                _GEO_CACHE[q_city] = hit
                break

    if hit is None:
        return {
            "ok": False,
            "mode": "LIVE_API",
            "provider": "open-meteo",
            "summary": f"未找到城市「{raw_city}」的地理坐标，请确认城市名。",
            "details": {"city_query": raw_city, "error": "city_not_found"},
        }

    lat = float(hit["latitude"])
    lon = float(hit["longitude"])
    city_label = str(hit.get("name") or raw_city)
    admin = str(hit.get("admin1") or "")
    country = str(hit.get("country") or "")

    fc_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 3,
        }
    )
    fc = json.loads(_http_get_text(fc_url, timeout=6.0))
    cur = fc.get("current") or {}
    daily = fc.get("daily") or {}

    cur_t = cur.get("temperature_2m")
    cur_app = cur.get("apparent_temperature")
    cur_hum = cur.get("relative_humidity_2m")
    cur_wind = cur.get("wind_speed_10m")
    cur_wmo = int(cur.get("weather_code", 0) or 0)
    cur_desc = WMO_ZH.get(cur_wmo, f"天气码{cur_wmo}")

    dates = daily.get("time") or []
    d_wmo = daily.get("weather_code") or []
    d_max = daily.get("temperature_2m_max") or []
    d_min = daily.get("temperature_2m_min") or []
    d_rain = daily.get("precipitation_probability_max") or []

    day_names = ["今天", "明天", "后天"]
    day_items = []
    for i in range(min(3, len(dates))):
        w_desc = WMO_ZH.get(int(d_wmo[i] or 0), "")
        rain_p = d_rain[i] if i < len(d_rain) and d_rain[i] is not None else 0
        day_items.append(
            {
                "label": day_names[i],
                "date": dates[i],
                "weather": w_desc,
                "min_c": d_min[i],
                "max_c": d_max[i],
                "precip_prob_pct": rain_p,
            }
        )

    # Pick requested target day focus
    dl = raw_date.lower()
    focus_idx = 0
    if any(k in dl for k in ("明天", "明日", "tomorrow", "tmr")):
        focus_idx = 1 if len(day_items) > 1 else 0
    elif any(k in dl for k in ("后天", "day after")):
        focus_idx = 2 if len(day_items) > 2 else 0

    parts = [f"{city_label}当前{cur_desc} {cur_t}°C(体感{cur_app}°C, 湿度{cur_hum}%, 风速{cur_wind}km/h)"]
    if day_items:
        f_day = day_items[focus_idx]
        parts.append(
            f"{f_day['label']}({f_day['date']}){f_day['weather']} {f_day['min_c']}~{f_day['max_c']}°C 降水概率{f_day['precip_prob_pct']}%"
        )
        other_idx = 1 if focus_idx == 0 else 0
        if other_idx < len(day_items) and other_idx != focus_idx:
            o_day = day_items[other_idx]
            parts.append(
                f"{o_day['label']}{o_day['weather']} {o_day['min_c']}~{o_day['max_c']}°C 降水{o_day['precip_prob_pct']}%"
            )

    summary = "；".join(parts)
    return {
        "ok": True,
        "mode": "LIVE_API",
        "provider": "open-meteo",
        "summary": summary,
        "details": {
            "city": city_label,
            "region": admin,
            "country": country,
            "lat": lat,
            "lon": lon,
            "requested_date": raw_date,
            "observed_time": cur.get("time"),
            "current": {
                "weather": cur_desc,
                "temp_c": cur_t,
                "feels_like_c": cur_app,
                "humidity_pct": cur_hum,
                "wind_kmh": cur_wind,
            },
            "forecast": day_items,
        },
    }


# ---------------------------------------------------------------------------
# 2. REAL LIVE WEB / INFO SEARCH EXECUTOR (Wikipedia API + Google News RSS)
# ---------------------------------------------------------------------------
def _fetch_wiki_sync(query: str, lang: str) -> list[dict[str, Any]]:
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
            "format": "json",
            "utf8": 1,
        }
    )
    data = json.loads(_http_get_text(url, timeout=6.0))
    hits = data.get("query", {}).get("search", [])
    if not hits:
        return []
    # Fetch concise lead extract for the top page so PA-9B gets real factual prose
    top_title = hits[0]["title"]
    lead_extract = ""
    try:
        ext_url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exsentences": 2,
                "titles": top_title,
                "format": "json",
                "utf8": 1,
            }
        )
        ext_data = json.loads(_http_get_text(ext_url, timeout=5.0))
        pages = (ext_data.get("query") or {}).get("pages") or {}
        for p in pages.values():
            if p.get("extract"):
                lead_extract = re.sub(r"\s+", " ", p["extract"]).strip()[:220]
                break
    except Exception:
        pass

    out = []
    for idx, h in enumerate(hits[:2]):
        match_snip = _strip_html(h.get("snippet", ""))[:160]
        if idx == 0 and lead_extract:
            # Keep matched snippet too when it contains concrete specs/numbers not in the generic lead
            snip = f"{match_snip} | {lead_extract}"[:220] if (match_snip and match_snip[:24] not in lead_extract) else lead_extract
        else:
            snip = match_snip
        out.append(
            {
                "source": f"wikipedia:{lang}",
                "title": h.get("title", ""),
                "snippet": snip,
                "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(h.get('title', '').replace(' ', '_'))}",
            }
        )
    return out


def _fetch_gnews_sync(query: str, is_zh: bool) -> list[dict[str, Any]]:
    params = (
        {"q": query, "hl": "zh-CN", "gl": "CN", "ceid": "CN:zh-Hans"}
        if is_zh
        else {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    )
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
    xml_txt = _http_get_text(url, timeout=6.5)
    root = ET.fromstring(xml_txt)
    items = []
    for it in root.findall("./channel/item")[:4]:
        title = (it.findtext("title") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        link = (it.findtext("link") or "").strip()
        if title:
            items.append({"source": "google-news-rss", "title": title, "pub_date": pub, "url": link})
    return items


def _build_en_tech_query(query: str) -> Optional[str]:
    """For mixed zh/en tech queries like 'A100 显存 规格', build a crisp English technical query for en.wikipedia."""
    ascii_toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-_+]*", query or "")
    if not ascii_toks:
        return None
    extra = []
    if any(k in query for k in ("显存", "内存", "带宽", "规格", "参数")):
        extra.extend(["GPU", "memory", "HBM"])
    elif any(k in query for k in ("架构", "模型", "芯片")):
        extra.append("architecture")
    return " ".join(ascii_toks + extra)


async def _exec_real_web_search_async(args: dict[str, Any]) -> dict[str, Any]:
    query = str(
        args.get("query") or args.get("q") or args.get("keyword") or args.get("topic") or "人工智能最新进展"
    ).strip()
    is_zh = _has_cjk(query)
    primary_wiki = "zh" if is_zh else "en"
    secondary_wiki = "en" if is_zh else "zh"
    en_tech_q = _build_en_tech_query(query) if is_zh else None

    async def safe_wiki(q_str: str, lang: str) -> list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(_fetch_wiki_sync, q_str, lang)
        except Exception:
            return []

    async def safe_gnews() -> list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(_fetch_gnews_sync, query, is_zh)
        except Exception:
            return []

    coros = [safe_wiki(query, primary_wiki), safe_gnews()]
    if en_tech_q:
        coros.append(safe_wiki(en_tech_q, "en"))
    results = await asyncio.gather(*coros)
    wiki_hits = results[0]
    news_hits = results[1]
    en_tech_hits = results[2] if len(results) > 2 else []

    if not wiki_hits and not en_tech_hits:
        wiki_hits = await safe_wiki(query, secondary_wiki)

    pieces: list[str] = []
    # Prefer English technical wiki hit when it matches concrete specs for mixed zh/en tech queries (e.g. A100 HBM2e)
    if en_tech_hits:
        top_en = en_tech_hits[0]
        pieces.append(f"[技术百科] {top_en['title']}: {top_en['snippet'][:145]}")
    elif wiki_hits:
        top = wiki_hits[0]
        pieces.append(f"[百科] {top['title']}: {top['snippet'][:145]}")
    if news_hits:
        top_news = " | ".join(n["title"][:60] for n in news_hits[:2])
        pieces.append(f"[资讯] {top_news}")

    if not pieces:
        return {
            "ok": False,
            "mode": "LIVE_API",
            "provider": "wikipedia+google-news",
            "summary": f"联网搜索「{query}」未命中结果。",
            "details": {"query": query, "wiki": [], "news": []},
        }

    summary = f"搜索「{query}」: " + "；".join(pieces)
    return {
        "ok": True,
        "mode": "LIVE_API",
        "provider": "wikipedia+google-news",
        "summary": summary[:300],
        "details": {
            "query": query,
            "wiki": en_tech_hits + wiki_hits,
            "news": news_hits,
        },
    }


# ---------------------------------------------------------------------------
# 3. REALISTIC ASYNC MOCK EXECUTOR (All Other Tools + Any Zero-Shot Custom Tool)
# ---------------------------------------------------------------------------
async def _exec_mock_tool_async(tool_name: str, args: dict[str, Any], action: str = "RUN") -> dict[str, Any]:
    tn = (tool_name or "custom_tool").strip()
    # Realistic non-blocking async delay so timeline clearly shows parallel execution while Row-0 listens
    sim_delay = 0.55 if tn in ("set_ac", "zone_climate_control", "control_lights", "set_reminder") else 0.85
    await asyncio.sleep(sim_delay)

    a = dict(args or {})
    rng = random.Random(f"{tn}:{json.dumps(a, sort_keys=True, ensure_ascii=False)}")

    if tn == "search_flights":
        orig = a.get("origin", "上海")
        dest = a.get("destination", "北京")
        dt = a.get("date", "明天")
        flights = [
            {"flight": "CA1502", "dep": "08:00", "arr": "10:15", "price_cny": 1180},
            {"flight": "MU5103", "dep": "10:15", "arr": "12:30", "price_cny": 940},
            {"flight": "HO1251", "dep": "14:20", "arr": "16:35", "price_cny": 760},
        ]
        summary = f"[MOCK] {dt}{orig}→{dest} 3班直飞: CA1502 08:00 ¥1180; MU5103 10:15 ¥940; HO1251 14:20 ¥760(最低)"
        details = {"origin": orig, "destination": dest, "date": dt, "flights": flights}
    elif tn == "book_flight":
        orig = a.get("origin", "杭州")
        dest = a.get("destination", "北京")
        dt = a.get("date", "明天")
        dep = a.get("dep_time") or a.get("time") or "08:00"
        code = f"FL-{rng.randint(1000,9999)}"
        summary = f"[MOCK] 经凭证授权：已出票 {dt} {orig}→{dest} {dep} 航班（订单号 #{code}）"
        details = {"origin": orig, "destination": dest, "date": dt, "dep_time": dep, "order_id": code}
    elif tn == "check_stock":
        sym = str(a.get("symbol", "NVDA")).upper()
        base = {"NVDA": 138.4, "AAPL": 229.6, "TSLA": 342.1, "MSFT": 428.5}.get(sym, round(rng.uniform(40, 300), 2))
        chg = round(rng.uniform(-2.8, 4.2), 2)
        sign = "+" if chg >= 0 else ""
        summary = f"[MOCK] {sym} 最新模拟报价 ${base:.2f} ({sign}{chg}%)，成交活跃"
        details = {"symbol": sym, "price_usd": base, "change_pct": chg}
    elif tn == "navigate_route":
        dest = a.get("destination", "目的地")
        mins = rng.randint(24, 55)
        km = round(mins * rng.uniform(0.65, 1.05), 1)
        summary = f"[MOCK] 导航至{dest}: 推荐最快路线 {mins}分钟 / {km}公里，当前路况畅通"
        details = {"destination": dest, "eta_min": mins, "distance_km": km, "traffic": "畅通"}
    elif tn == "zone_climate_control":
        drv = a.get("driver_temp_c", 24)
        pas = a.get("passenger_temp_c", 24)
        fan = a.get("fan_speed", 1)
        summary = f"[MOCK] 座舱空调已执行: 主驾{drv}°C / 副驾{pas}°C / 风量{fan}档"
        details = {"driver_temp_c": drv, "passenger_temp_c": pas, "fan_speed": fan, "ack": True}
    elif tn == "set_ac":
        room = a.get("room", "living_room")
        temp = a.get("temp_c", 24)
        summary = f"[MOCK] {room} 空调已设为 {temp}°C"
        details = {"room": room, "temp_c": temp, "ack": True}
    elif tn == "control_lights":
        room = a.get("room", "living_room")
        st = a.get("state", "on")
        summary = f"[MOCK] {room} 灯光已切换为 {st}"
        details = {"room": room, "state": st, "ack": True}
    elif tn == "set_reminder":
        title = a.get("title", "提醒事项")
        mins = a.get("minutes", 15)
        summary = f"[MOCK] 提醒「{title}」已设定，将于 {mins} 分钟后响铃"
        details = {"title": title, "minutes": mins, "reminder_id": f"RM-{rng.randint(1000,9999)}"}
    elif tn == "book_restaurant":
        rest = a.get("restaurant", "restaurant")
        guests = a.get("guests", 2)
        tm = a.get("time", "19:30")
        code = f"BK-{rng.randint(1000,9999)}"
        summary = f"[MOCK] 已预订 {rest} {guests}人位 ({tm})，确认号 {code}"
        details = {"restaurant": rest, "guests": guests, "time": tm, "confirm_code": code}
    elif tn == "send_email":
        to = a.get("to", "收件人")
        subj = a.get("subject", "无主题")
        summary = f"[MOCK] 邮件已发给 {to}（主题「{subj}」），回执 #EM-{rng.randint(1000,9999)}"
        details = {"to": to, "subject": subj, "sent_at": datetime.now().strftime("%H:%M:%S")}
    elif tn == "bank_transfer":
        rec = a.get("recipient", "收款人")
        amt = a.get("amount", 0)
        summary = f"[MOCK] 经凭证授权：向 {rec} 转账 ¥{amt} 已提交，流水 #TX-{rng.randint(10000,99999)}"
        details = {"recipient": rec, "amount": amt, "status": "SUBMITTED"}
    elif tn == "deploy_service":
        env = a.get("env", "prod")
        br = a.get("branch", "main")
        summary = f"[MOCK] 经凭证授权：分支 {br} 已发布到 {env}（灰度 10% 健康）"
        details = {"env": env, "branch": br, "rollout": "10%"}
    else:
        arg_s = ", ".join(f"{k}={v}" for k, v in a.items())
        summary = f"[MOCK] {tn}({arg_s}) 已模拟执行完成"
        details = {"tool_name": tn, "args": a, "action": action}

    return {
        "ok": True,
        "mode": "MOCK",
        "provider": "mock_sandbox",
        "summary": summary,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------
async def execute_tool_async(
    *,
    task_id: str,
    tool_name: str,
    args: dict[str, Any],
    epoch: int = 1,
    action: str = "RUN",
) -> dict[str, Any]:
    """Execute a tool asynchronously: REAL live API for weather/web_search, realistic MOCK for all others."""
    t0 = time.perf_counter()
    tn = (tool_name or "").strip()
    tn_low = tn.lower()
    try:
        if tn_low in REAL_WEATHER_TOOLS:
            res = await asyncio.to_thread(_exec_real_weather_sync, dict(args or {}))
        elif tn_low in REAL_SEARCH_TOOLS:
            res = await _exec_real_web_search_async(dict(args or {}))
        else:
            res = await _exec_mock_tool_async(tn, dict(args or {}), action=action)
    except Exception as exc:
        res = {
            "ok": False,
            "mode": "LIVE_API" if is_real_tool(tn) else "MOCK",
            "provider": "error",
            "summary": f"工具 {tn} 执行异常: {str(exc)[:120]}",
            "details": {"error": str(exc)},
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "task_id": task_id,
        "tool_name": tn,
        "epoch": epoch,
        "action": action,
        "elapsed_ms": elapsed_ms,
        "args_used": dict(args or {}),
        **res,
    }

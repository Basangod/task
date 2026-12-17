#!/usr/bin/env python3
"""Local, standard-library-only order tracker for Meera's home bakery."""

from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import uuid
from urllib.request import Request, urlopen
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
MESSAGES_FILE = ROOT / "messages.txt"
INDEX_FILE = ROOT / "index.html"
WHATSAPP_LOG_FILE = ROOT / "whatsapp_log.json"
AI_PARSE_CACHE_FILE = ROOT / "ai_parse_cache.json"
REFERENCE_DATE = date(2026, 12, 16)
REPEAT_CUSTOMERS = {"anjali", "farhan", "kavya"}
CAKE_LIMIT_KG = 4.0
MESSAGE_PATTERN = re.compile(r"^\s*(\d{1,2}:\d{2})\s+([^:]+):\s*(.*?)\s*$")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = {"llama-3.3-70b-versatile", "llama-3.1-8b-instant"}


def load_dotenv():
    dotenv_file = ROOT / ".env"
    if not dotenv_file.exists():
        return
    for line in dotenv_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        name = name.strip()
        value = value.strip().strip("\"'")
        if name and name not in os.environ:
            os.environ[name] = value


load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant").strip()
if GROQ_MODEL not in GROQ_MODELS:
    GROQ_MODEL = "llama-3.1-8b-instant"
AI_MODE = "groq" if GROQ_API_KEY else "fallback"


def _load_json_file(path, default):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _save_json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


AI_PARSE_CACHE = _load_json_file(AI_PARSE_CACHE_FILE, {})
WHATSAPP_LOG = _load_json_file(WHATSAPP_LOG_FILE, [])


def _new_log_entry(customer, direction, text, tag, time_text=None):
    return {
        "id": "wa-{}".format(uuid.uuid4().hex),
        "time": time_text or datetime.now().strftime("%H:%M"),
        "customer": customer,
        "direction": direction,
        "text": text,
        "tag": tag,
    }


def _seed_whatsapp_log():
    if not MESSAGES_FILE.exists():
        MESSAGES_FILE.touch()
    if WHATSAPP_LOG:
        return
    for raw_line in MESSAGES_FILE.read_text(encoding="utf-8").splitlines():
        match = MESSAGE_PATTERN.match(raw_line)
        if not match:
            continue
        time_text, customer, text = match.groups()
        if "[DASHBOARD_CANCEL:" in text:
            continue
        WHATSAPP_LOG.append(_new_log_entry(
            customer.strip(), "in", text, "message", time_text))
    _save_json_file(WHATSAPP_LOG_FILE, WHATSAPP_LOG)


_seed_whatsapp_log()


def parse_date(text):
    lowered = text.lower()
    if re.search(r"\b(tomorrow|tmrw|tomm?orow)\b", lowered):
        return REFERENCE_DATE + timedelta(days=1)
    if re.search(r"\bfri(?:day)?\b", lowered):
        return REFERENCE_DATE + timedelta(days=2)
    if re.search(r"\bsat(?:urday)?\b", lowered):
        return REFERENCE_DATE + timedelta(days=3)
    if re.search(r"\btoday\b", lowered):
        return REFERENCE_DATE
    return None


def cake_weight(text):
    lowered = text.lower()
    if re.search(r"\bone\s+and\s+a\s+half\s*(?:kg|kilo(?:gram)?s?)\b", lowered):
        return 1.5
    if re.search(r"\bhalf\s*(?:kg|kilo(?:gram)?s?)\b", lowered):
        return 0.5
    match = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:kg|kilo(?:gram)?s?)\b", lowered)
    if match:
        return float(match.group(1))
    return None


def named_quantity(text, pattern):
    match = re.search(pattern, text, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def parse_message_with_groq(raw_line, current_orders):
    """Return a validated Groq parse, or None so deterministic parsing can take over."""
    global AI_MODE
    if not GROQ_API_KEY:
        AI_MODE = "fallback"
        return None

    message_match = MESSAGE_PATTERN.match(raw_line)
    message_customer = message_match.group(2).strip() if message_match else ""
    relevant_orders = [
        {
            "customer": order["customer"],
            "date": order["date"],
            "items": order["items"],
            "status": order["status"],
        }
        for order in current_orders
        if order["customer"].casefold() == message_customer.casefold()
        and order["status"] == "Confirmed"
    ]
    prompt = {
        "reference_date": "Wednesday 2026-12-16",
        "current_orders": relevant_orders,
        "message": raw_line,
        "instructions": (
            "Parse the one WhatsApp message using the reference date. Return only a JSON "
            "object with action (new_order, edit_order, cancel_order, payment, inquiry, "
            "ambiguous_repeat, or duplicate), customer, time, date as YYYY-MM-DD or null, "
            "fulfillment as pickup, delivery, or null, items as objects with name, numeric "
            "qty, unit, and boolean eggless, payment_amount as a number or null, needs_reply "
            "as a boolean, and draft_reply as a string or null. Do not invent order details."
        ),
    }
    request_body = json.dumps({
        "model": GROQ_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You classify bakery WhatsApp messages into JSON."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
    }).encode("utf-8")
    request = Request(
        GROQ_ENDPOINT,
        data=request_body,
        headers={
            "Authorization": "Bearer " + GROQ_API_KEY,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        parsed = json.loads(response_data["choices"][0]["message"]["content"])
        actions = {
            "new_order", "edit_order", "cancel_order", "payment", "inquiry",
            "ambiguous_repeat", "duplicate",
        }
        if parsed.get("action") not in actions or not isinstance(parsed.get("items"), list):
            raise ValueError("Groq returned an invalid message classification.")
        if not isinstance(parsed.get("needs_reply", False), bool):
            raise ValueError("Groq returned an invalid needs_reply value.")
        message_match = MESSAGE_PATTERN.match(raw_line)
        default_time, default_customer = message_match.group(1, 2) if message_match else ("", "")
        parsed.setdefault("customer", default_customer.strip())
        parsed.setdefault("time", default_time)
        parsed.setdefault("date", None)
        parsed.setdefault("fulfillment", None)
        parsed.setdefault("payment_amount", None)
        parsed.setdefault("draft_reply", None)
        parsed.setdefault("needs_reply", False)
        if not isinstance(parsed["customer"], str) or not parsed["customer"].strip():
            parsed["customer"] = default_customer.strip()
        if not isinstance(parsed["time"], str) or not parsed["time"].strip():
            parsed["time"] = default_time
        if parsed["fulfillment"] not in (None, "pickup", "delivery"):
            raise ValueError("Groq returned an invalid fulfillment value.")
        if parsed["date"] is not None:
            date.fromisoformat(parsed["date"])
        if parsed["payment_amount"] is not None:
            amount = float(parsed["payment_amount"])
            if not math.isfinite(amount) or amount < 0:
                raise ValueError("Groq returned an invalid payment amount.")
        for item in parsed["items"]:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not isinstance(item.get("qty"), (int, float))
                or not math.isfinite(float(item.get("qty", 0)))
                or item.get("qty", 0) <= 0
                or not isinstance(item.get("unit"), str)
                or not isinstance(item.get("eggless"), bool)
            ):
                raise ValueError("Groq returned an invalid item.")
        AI_MODE = "groq"
        return parsed
    except Exception as error:
        AI_MODE = "fallback"
        print("Groq parsing unavailable; using local parser: {}".format(error))
        return None


def _structured_order_items(parsed_items):
    result = []
    for parsed_item in parsed_items:
        if not isinstance(parsed_item, dict):
            continue
        name = str(parsed_item.get("name", "")).lower()
        unit = str(parsed_item.get("unit", "")).lower()
        try:
            quantity = float(parsed_item.get("qty", 0))
        except (TypeError, ValueError):
            continue
        if quantity <= 0:
            continue
        if "red velvet" in name:
            item_name, item_unit, unit_price = "Red velvet cake", "kg", 950
        elif "chocolate" in name or "truffle" in name or "choco" in name:
            item_name, item_unit, unit_price = "Chocolate truffle cake", "kg", 800
        elif "brown" in name:
            item_name, item_unit, unit_price = "Brownies", "each", 60
        elif "cupcake" in name:
            item_name, item_unit, unit_price = "Cupcakes", "each", 0
        elif "cookie" in name or "jar" in name:
            item_name, item_unit, unit_price = "Cookie jars", "each", 350
        else:
            continue
        if item_unit == "kg" and unit not in {"kg", "kilo", "kilogram", ""}:
            continue
        if item_unit != "kg" and not quantity.is_integer():
            continue
        result.append({
            "name": item_name,
            "quantity": quantity,
            "unit": item_unit,
            "unit_price": unit_price,
            "eggless": bool(parsed_item.get("eggless", False)),
        })
    return result


def order_items(text):
    lowered = text.lower()
    items = []
    weight = cake_weight(text)
    if weight is not None and ("truffle" in lowered or "choco" in lowered):
        items.append({"name": "Chocolate truffle cake", "quantity": weight, "unit": "kg",
                      "unit_price": 800, "eggless": "eggless" in lowered})
    elif weight is not None and "red velvet" in lowered:
        items.append({"name": "Red velvet cake", "quantity": weight, "unit": "kg",
                      "unit_price": 950, "eggless": "eggless" in lowered})
    elif weight is not None and "cake" in lowered:
        items.append({"name": "Chocolate truffle cake", "quantity": weight, "unit": "kg",
                      "unit_price": 800, "eggless": "eggless" in lowered})

    brownies = named_quantity(text, r"\b(\d+)\s+brown(?:ie|ies)\b")
    cupcakes = named_quantity(text, r"\b(\d+)\s+cupcakes?\b")
    jars = named_quantity(text, r"\b(\d+)\s+cookie\s+jars?\b")
    if brownies:
        items.append({"name": "Brownies", "quantity": brownies, "unit": "each",
                      "unit_price": 60})
    if cupcakes:
        items.append({"name": "Cupcakes", "quantity": cupcakes, "unit": "each",
                      "unit_price": 0})
    if jars:
        items.append({"name": "Cookie jars", "quantity": jars, "unit": "each",
                      "unit_price": 350})
    return items


def item_cost(item):
    if item["name"] == "Cupcakes":
        quantity = int(item["quantity"])
        return (quantity // 6) * 270 + (quantity % 6) * 50
    eggless_surcharge = 100 if item["unit"] == "kg" and item.get("eggless") else 0
    return round(item["quantity"] * (item["unit_price"] + eggless_surcharge))


def calculate_order(order):
    subtotal = sum(item_cost(item) for item in order["items"])
    discount = round(subtotal * 0.10) if order["customer"].lower() in REPEAT_CUSTOMERS else 0
    after_discount = subtotal - discount
    delivery = 80 if order["fulfillment"] == "Delivery" and after_discount < 1500 else 0
    return {
        "subtotal": subtotal,
        "discount": discount,
        "delivery": delivery,
        "total": after_discount + delivery,
    }


def parse_messages():
    orders = []
    raw_messages = []
    seen_contents = set()

    for line_number, raw_line in enumerate(MESSAGES_FILE.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        match = MESSAGE_PATTERN.match(raw_line)
        if not match:
            raise ValueError("Invalid message format on line {}: {!r}".format(line_number, raw_line))
        time_text, customer, content = match.groups()
        customer = customer.strip()
        normalized_content = " ".join(content.lower().split())
        record = {
            "time": time_text,
            "customer": customer,
            "text": content,
            "_ai_result": AI_PARSE_CACHE.get(raw_line),
        }
        raw_messages.append(record)
        ai_result = AI_PARSE_CACHE.get(raw_line)

        duplicate_key = (customer.lower(), normalized_content)
        if duplicate_key in seen_contents:
            record["classification"] = "duplicate"
            continue
        seen_contents.add(duplicate_key)

        lowered = content.lower()
        customer_orders = [order for order in orders
                           if order["customer"].lower() == customer.lower()]

        ai_action = ai_result.get("action") if isinstance(ai_result, dict) else None
        if ai_action == "duplicate":
            record["classification"] = "duplicate"
            continue

        if ai_action == "cancel_order" or re.search(r"\bcancel\b", lowered):
            active = next((order for order in reversed(customer_orders)
                           if order["status"] == "Confirmed"), None)
            if active:
                active["status"] = "Cancelled"
                active["updated_at"] = time_text
                record["classification"] = (
                    "dashboard_cancellation" if "[DASHBOARD_CANCEL:" in content else "cancellation")
            else:
                record["classification"] = "inquiry"
            continue

        payment = re.search(r"\bpaid\s+(?:rs\.?\s*)?(\d+(?:\.\d+)?)", lowered)
        if ai_action == "payment" or payment:
            active = next((order for order in reversed(customer_orders)
                           if order["status"] == "Confirmed"), None)
            if active:
                amount = (
                    ai_result.get("payment_amount")
                    if ai_action == "payment" and ai_result else None
                )
                if amount is None and payment:
                    amount = payment.group(1)
                if amount is not None:
                    active["paid"] += float(amount)
                    active["payment_method"] = "GPay" if "gpay" in lowered else "Unspecified"
                    record["classification"] = "payment"
                else:
                    record["classification"] = "inquiry"
            else:
                record["classification"] = "payment_without_order"
            continue

        if ai_action == "edit_order" or re.search(r"\b(sorry\s+)?make\s+the\s+cupcakes?\b", lowered):
            active = next((order for order in reversed(customer_orders)
                           if order["status"] == "Confirmed"), None)
            if active:
                if ai_action == "edit_order" and ai_result:
                    updated_items = _structured_order_items(ai_result.get("items", []))
                    if updated_items:
                        for updated_item in updated_items:
                            existing = next((
                                item for item in active["items"]
                                if item["name"] == updated_item["name"]
                            ), None)
                            if existing:
                                existing["quantity"] = updated_item["quantity"]
                                existing["eggless"] = updated_item["eggless"]
                            else:
                                active["items"].append(updated_item)
                        active["updated_at"] = time_text
                        record["classification"] = "edit"
                        continue
                cupcake_item = next((item for item in active["items"]
                                     if item["name"] == "Cupcakes"), None)
                ai_cupcake = next((
                    item for item in _structured_order_items(ai_result.get("items", []))
                    if item["name"] == "Cupcakes"
                ), None) if ai_result else None
                quantity = ai_cupcake["quantity"] if ai_cupcake else named_quantity(
                    content, r"\b(\d+)\s+not\s+\d+\b")
                if not quantity:
                    quantity = named_quantity(content, r"\b(\d+)\s+cupcakes?\b")
                if cupcake_item and quantity:
                    cupcake_item["quantity"] = quantity
                    active["updated_at"] = time_text
                    record["classification"] = "edit"
                    continue

        items = _structured_order_items(ai_result.get("items", [])) if (
            ai_action == "new_order" and ai_result
        ) else []
        if not items:
            items = order_items(content)
        if items:
            parsed_date = ai_result.get("date") if ai_action == "new_order" and ai_result else None
            try:
                ordered_on = date.fromisoformat(parsed_date) if parsed_date else parse_date(content)
            except (TypeError, ValueError):
                ordered_on = parse_date(content)
            parsed_fulfillment = ai_result.get("fulfillment") if ai_result else None
            fulfillment = (
                "Pickup" if parsed_fulfillment == "pickup" else
                "Delivery" if parsed_fulfillment == "delivery" else
                "Pickup" if re.search(r"\bpickup\b", lowered) else
                "Delivery" if re.search(r"\bdeliver(?:y)?\b", lowered) else "Unspecified"
            )
            invalid_weight = any(
                item["unit"] == "kg"
                and abs(item["quantity"] * 2 - round(item["quantity"] * 2)) > 1e-9
                for item in items
            )
            status = "Rejected" if ordered_on == REFERENCE_DATE or invalid_weight else "Confirmed"
            order = {
                "id": "order-{}".format(len(orders) + 1),
                "customer": customer,
                "items": items,
                "date": ordered_on.isoformat() if ordered_on else None,
                "date_label": ordered_on.strftime("%a %d %b") if ordered_on else "Unspecified",
                "fulfillment": fulfillment,
                "status": status,
                "created_at": time_text,
                "updated_at": time_text,
                "paid": 0,
            }
            if invalid_weight:
                order["status_reason"] = "Cake quantities must be in 0.5 kg steps."
            orders.append(order)
            if ordered_on == REFERENCE_DATE:
                record["classification"] = "rejected_same_day"
            elif invalid_weight:
                record["classification"] = "rejected_invalid_weight"
            else:
                record["classification"] = "order"
        elif "same as last time" in lowered or "same as before" in lowered:
            record["classification"] = "ambiguous_repeat"
        else:
            record["classification"] = (
                "ambiguous_repeat" if ai_action == "ambiguous_repeat" else "inquiry")

    for order in orders:
        order["pricing"] = calculate_order(order)
        order["paid"] = min(order["paid"], order["pricing"]["total"])
        order["due"] = order["pricing"]["total"] - order["paid"]
    return orders, raw_messages


def build_data():
    orders, raw_messages = parse_messages()
    active_orders = [order for order in orders if order["status"] == "Confirmed"]
    bills_by_customer = {}
    for order in active_orders:
        customer = order["customer"]
        bill = bills_by_customer.setdefault(customer, {
            "customer": customer, "subtotal": 0, "discount": 0, "delivery": 0,
            "total": 0, "paid": 0, "due": 0,
        })
        for key in ("subtotal", "discount", "delivery", "total"):
            bill[key] += order["pricing"][key]
        bill["paid"] += order["paid"]
        bill["due"] += order["due"]

    baking = {}
    for order in active_orders:
        if not order["date"]:
            continue
        day = baking.setdefault(order["date"], {
            "date": order["date"], "label": order["date_label"],
            "cake_kg": 0, "limit_kg": CAKE_LIMIT_KG, "non_cake_items": [],
        })
        for item in order["items"]:
            if item["unit"] == "kg":
                day["cake_kg"] += item["quantity"]
            else:
                day["non_cake_items"].append("{} x{} ({})".format(
                    item["name"], item["quantity"], order["customer"]))
    baking_plan = sorted(baking.values(), key=lambda entry: entry["date"])
    for day in baking_plan:
        day["cake_kg"] = round(day["cake_kg"], 2)
        day["status"] = "OVER" if day["cake_kg"] > CAKE_LIMIT_KG else "OK"

    replies = []
    for message in raw_messages:
        kind = message.get("classification")
        customer = message["customer"]
        ai_message = message.get("_ai_result")
        if kind == "ambiguous_repeat":
            reason = "Order details are unclear"
            draft = ("Hi {}, could you remind me what you ordered last time and confirm "
                     "the date and pickup/delivery?").format(customer)
        elif kind == "inquiry":
            reason = "Product inquiry needs a reply"
            draft = ("Hi {}, thanks for checking! Please let me know what you would like "
                     "and your preferred date.").format(customer)
        elif kind == "rejected_same_day":
            reason = "Same-day request does not meet the 24-hour notice rule"
            draft = ("Hi {}, sorry, I need at least 24 hours' notice, so I can't take this "
                     "for today. I can check availability for tomorrow.").format(customer)
        elif kind == "rejected_invalid_weight":
            reason = "Cake quantities must be in 0.5 kg steps"
            draft = ("Hi {}, I make cakes in 0.5 kg steps. Could you confirm a quantity "
                     "such as 0.5 kg, 1 kg or 1.5 kg?").format(customer)
        elif kind == "cancellation":
            reason = "Order cancellation to acknowledge"
            draft = "Hi {}, your order is cancelled. Thanks for letting me know.".format(customer)
        elif kind in {"duplicate", "dashboard_cancellation"}:
            continue
        else:
            if not (ai_message and ai_message.get("needs_reply")):
                continue
            reason = "Groq flagged this message for a reply"
            draft = ai_message.get("draft_reply") or "Hi {}, thanks for your message.".format(customer)
        if ai_message and ai_message.get("needs_reply") and ai_message.get("draft_reply"):
            draft = ai_message["draft_reply"]
        replies.append({"customer": customer, "reason": reason, "draft": draft,
                        "time": message["time"]})
    for message in raw_messages:
        message.pop("_ai_result", None)

    summary = {
        "active_orders": len(active_orders),
        "total_revenue": sum(bill["total"] for bill in bills_by_customer.values()),
        "total_paid": sum(bill["paid"] for bill in bills_by_customer.values()),
        "total_due": sum(bill["due"] for bill in bills_by_customer.values()),
    }
    return {
        "orders": orders,
        "bills": list(bills_by_customer.values()),
        "summary": summary,
        "baking_plan": baking_plan,
        "replies": replies,
        "raw_messages": raw_messages,
        "whatsapp_log": WHATSAPP_LOG,
        "ai_mode": AI_MODE,
    }


def _append_incoming_lines(lines):
    for line in lines:
        match = MESSAGE_PATTERN.match(line)
        time_text, customer, text = match.groups()
        customer = customer.strip()
        parsed = parse_message_with_groq(line, build_data()["orders"])
        if parsed:
            AI_PARSE_CACHE[line] = parsed
        with MESSAGES_FILE.open("a", encoding="utf-8") as output:
            output.write(line + "\n")
        tag = parsed["action"] if parsed else "incoming"
        WHATSAPP_LOG.append(_new_log_entry(customer, "in", text, tag, time_text))
    _save_json_file(WHATSAPP_LOG_FILE, WHATSAPP_LOG)
    _save_json_file(AI_PARSE_CACHE_FILE, AI_PARSE_CACHE)


def _incoming_lines(payload):
    if isinstance(payload, dict) and "customer" in payload and "text" in payload:
        customer = str(payload["customer"]).strip()
        text = str(payload["text"]).strip()
        if not customer or not text or ":" in customer or "\n" in customer:
            raise ValueError("Provide a customer name and message text.")
        return ["{}  {}: {}".format(datetime.now().strftime("%H:%M"), customer, text)]

    if isinstance(payload, dict):
        message_text = payload.get("messages", "")
    elif isinstance(payload, str):
        message_text = payload
    else:
        message_text = ""
    if not isinstance(message_text, str) or not message_text.strip():
        raise ValueError("Provide a customer/message or timestamped WhatsApp message.")
    lines = [line.strip() for line in message_text.splitlines() if line.strip()]
    invalid = [line for line in lines if not MESSAGE_PATTERN.match(line)]
    if invalid:
        raise ValueError("Each message must use HH:MM Customer: message format.")
    return lines


class BakeryHandler(BaseHTTPRequestHandler):
    def _write_body(self, body):
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._write_body(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            body = INDEX_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self._write_body(body)
        elif path == "/api/data":
            self._send_json(build_data())
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1024 * 1024:
                self._send_json({"error": "Request body is too large."}, 413)
                return
            raw_body = self.rfile.read(length).decode("utf-8")
            try:
                payload = json.loads(raw_body)
            except json.JSONDecodeError:
                payload = raw_body

            if path == "/api/messages":
                lines = _incoming_lines(payload)
                _append_incoming_lines(lines)
                self._send_json(build_data())
                return

            if path == "/api/orders/cancel":
                if not isinstance(payload, dict):
                    self._send_json({"error": "Provide an order id or customer name."}, 400)
                    return
                data = build_data()
                active_orders = [order for order in data["orders"]
                                 if order["status"] == "Confirmed"]
                order_id = payload.get("order_id") or payload.get("id")
                customer = str(payload.get("customer", "")).strip()
                selected = next((
                    order for order in reversed(active_orders)
                    if (order_id and order["id"] == order_id) or
                    (not order_id and customer and
                     order["customer"].casefold() == customer.casefold())
                ), None)
                if not selected:
                    self._send_json({"error": "No active order found for that customer/order."}, 404)
                    return
                cancellation_id = uuid.uuid4().hex
                time_text = datetime.now().strftime("%H:%M")
                marker = "{}  {}: [DASHBOARD_CANCEL:{}] cancel order".format(
                    time_text, selected["customer"], cancellation_id)
                with MESSAGES_FILE.open("a", encoding="utf-8") as output:
                    output.write(marker + "\n")
                text = (
                    "Hi {}, sorry—we have had to cancel your order for {}. Please let us "
                    "know if you'd like to reschedule or need a refund."
                ).format(selected["customer"], selected["date_label"])
                WHATSAPP_LOG.append(_new_log_entry(
                    selected["customer"], "out", text, "cancellation", time_text))
                _save_json_file(WHATSAPP_LOG_FILE, WHATSAPP_LOG)
                self._send_json(build_data())
                return

            if path == "/api/whatsapp/send":
                if not isinstance(payload, dict):
                    self._send_json({"error": "Provide customer and reply text."}, 400)
                    return
                customer = str(payload.get("customer", "")).strip()
                text = str(payload.get("text", "")).strip()
                if not customer or not text:
                    self._send_json({"error": "Provide customer and reply text."}, 400)
                    return
                WHATSAPP_LOG.append(_new_log_entry(customer, "out", text, "reply"))
                _save_json_file(WHATSAPP_LOG_FILE, WHATSAPP_LOG)
                self._send_json(build_data())
                return

            self.send_error(404, "Not found")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self._send_json({"error": str(error)}, 400)
        except OSError as error:
            self._send_json({"error": "Could not persist WhatsApp update: {}".format(error)}, 500)

    def log_message(self, format_string, *args):
        print("{} - {}".format(self.address_string(), format_string % args))


def print_summary():
    data = build_data()
    print("\nSolopreneur OS - Meera's Home Bakery")
    print("=" * 74)
    print("{:<14} {:>9} {:>9} {:>9} {:>9} {:>9}".format(
        "Customer", "Subtotal", "Discount", "Delivery", "Paid", "Due"))
    for bill in data["bills"]:
        print("{:<14} {:>9} {:>9} {:>9} {:>9} {:>9}".format(
            bill["customer"], bill["subtotal"], bill["discount"],
            bill["delivery"], bill["paid"], bill["due"]))
    summary = data["summary"]
    print("-" * 74)
    print("Revenue: Rs {} | Paid: Rs {} | Due: Rs {}".format(
        summary["total_revenue"], summary["total_paid"], summary["total_due"]))
    print("Active orders: {}".format(summary["active_orders"]))
    print("\nDaily cake plan")
    for day in data["baking_plan"]:
        extras = ", ".join(day["non_cake_items"]) or "No non-cake items"
        print("{}: {:.1f} / {:.1f} kg [{}] | {}".format(
            day["label"], day["cake_kg"], day["limit_kg"], day["status"], extras))
    print("\nDashboard: http://localhost:8000\n")


if __name__ == "__main__":
    print_summary()
    ThreadingHTTPServer(("localhost", 8000), BakeryHandler).serve_forever()

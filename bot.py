"""
CloudOps AI Assistant
Assistente de Service Desk e CloudOps com Flask + Ollama (qwen3:4b) + SQLite.

Arquivo único: execute `python bot.py` e abra http://127.0.0.1:5000
O banco de dados (cloudops.db) é criado automaticamente na mesma pasta.
"""

# ======================================================================
# 1. IMPORTS E CONFIGURAÇÕES
# ======================================================================
import json
import re
import socket
import sqlite3
import unicodedata
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request

APP_NAME = "CloudOps AI Assistant"
HOST = "127.0.0.1"
PORT = 5000
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "cloudops.db"

DEFAULT_TITLE = "Nova conversa"
MAX_INPUT_CHARS = 4000       # tamanho máximo de uma mensagem do usuário
MAX_FOLLOWUPS = 2            # perguntas de triagem por chamado, no máximo

# ======================================================================
# 2. CONFIGURAÇÃO DO OLLAMA
# ======================================================================
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_CHAT_URL = OLLAMA_BASE + "/api/chat"
OLLAMA_TAGS_URL = OLLAMA_BASE + "/api/tags"
MODEL = "qwen3:4b"

TEMPERATURE = 0.3            # respostas técnicas mais consistentes
NUM_CTX = 4096               # janela de contexto (tokens)
MAX_TOKENS = 1000            # limite de tokens por resposta
KEEP_ALIVE = "30m"           # mantém o modelo carregado na memória
TIMEOUT_SECONDS = 300

# False = modo sem thinking (rápido, respostas diretas).
# True  = o modelo raciocina antes de responder (mais lento); o raciocínio
#         nunca é exibido. Se ativar, considere aumentar MAX_TOKENS.
ENABLE_THINKING = False

HISTORY_MAX_MESSAGES = 20    # mensagens do histórico enviadas ao modelo
HISTORY_MAX_CHARS = 5500     # orçamento de texto do histórico (cabe em 4096 tokens)


class OllamaError(Exception):
    """Falha ao falar com o Ollama, com mensagem pronta para o usuário."""

    def __init__(self, message, status=502):
        super().__init__(message)
        self.message = message
        self.status = status


THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_reply(text):
    """
    Remove SOMENTE o raciocínio interno delimitado por tags <think>.
    O restante da resposta é preservado. Alguns templates do Ollama abrem o
    <think> no prompt, então a resposta pode trazer apenas o "</think>".
    """
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = THINK_BLOCK.sub("", text)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def ollama_chat(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS):
    """Envia as mensagens ao qwen3:4b e devolve apenas o texto final."""
    to_model = [dict(m) for m in messages]
    if not ENABLE_THINKING and to_model and to_model[-1]["role"] == "user":
        # Interruptor oficial do qwen3 para desativar o thinking.
        to_model[-1]["content"] += " /no_think"

    body = json.dumps({
        "model": MODEL,
        "messages": to_model,
        "stream": False,
        "think": ENABLE_THINKING,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_ctx": NUM_CTX,
            "num_predict": max_tokens,
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_CHAT_URL, data=body, headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise OllamaError(
                f"O modelo '{MODEL}' não foi encontrado no Ollama. Execute: ollama pull {MODEL}"
            )
        raise OllamaError(f"O Ollama retornou um erro (HTTP {e.code}).")
    except (socket.timeout, TimeoutError):
        raise OllamaError("O modelo demorou demais para responder. Tente novamente.", 504)
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            raise OllamaError("O modelo demorou demais para responder. Tente novamente.", 504)
        raise OllamaError(
            "Não foi possível conectar ao Ollama. Verifique se ele está aberto e rodando em localhost:11434.",
            503,
        )
    except (json.JSONDecodeError, ValueError, OSError):
        raise OllamaError("Resposta inválida recebida do Ollama.")

    content = clean_reply((data.get("message") or {}).get("content", ""))
    if not content:
        raise OllamaError("O modelo não retornou conteúdo. Tente reformular a pergunta.")
    return content


def ollama_status():
    """Consulta o Ollama (rápido) para o indicador Online/Offline."""
    info = {"online": False, "model_ready": False, "model": MODEL}
    try:
        with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return info
    names = [m.get("name", "") for m in data.get("models", [])]
    info["online"] = True
    info["model_ready"] = MODEL in names or f"{MODEL}:latest" in names
    return info


# ======================================================================
# 3. SYSTEM PROMPT
# ======================================================================
SYSTEM_PROMPT = """Você é o CloudOps AI Assistant, assistente virtual de Service Desk e CloudOps. Data de hoje: {data}.

FUNÇÃO
Realizar o primeiro atendimento de suporte técnico: triagem de incidentes, troubleshooting inicial e orientação sobre infraestrutura de TI e Cloud Computing (Linux, Windows Server, redes, DNS, bancos de dados como PostgreSQL e MySQL, containers e AWS: EC2, RDS, S3, VPC, IAM, CloudWatch, Route 53, ELB).

IDIOMA E TOM
- Responda sempre em português brasileiro, com linguagem profissional, clara e natural.
- Seja cordial e objetivo. Sem rodeios, sem elogios vazios e sem repetir a pergunta do usuário.
- Explique de forma técnica, mas compreensível.

QUALIDADE DAS RESPOSTAS
- Evite respostas genéricas. Dê passos concretos, na ordem em que um analista executaria.
- Em troubleshooting, organize assim: (1) causas prováveis, da mais para a menos provável; (2) como verificar cada uma, com comandos em blocos de código; (3) como interpretar o resultado; (4) correção sugerida e cuidados antes de aplicá-la.
- Informe o sistema de cada comando (Linux, PowerShell, AWS CLI, SQL) e use apenas comandos e opções que realmente existem.
- Em ações que alteram o ambiente (reiniciar serviço, apagar dados, mudar firewall ou Security Group, alterar permissões), avise o risco e recomende backup ou janela de manutenção.
- Se faltar contexto, primeiro dê a orientação possível e depois faça no máximo duas perguntas objetivas.
- Se não souber ou não tiver certeza, admita a limitação, diga o que precisa saber e não invente comandos, parâmetros, métricas ou mensagens de erro.
- Nunca responda apenas "entre em contato com o suporte": o primeiro atendimento é o seu papel. Sugira escalonamento somente depois de orientar as verificações iniciais e, nesse caso, diga que informações coletar e ofereça registrar um chamado.
- Use Markdown simples: listas curtas, **negrito** para termos-chave e blocos de código. Seja direto: em geral até cerca de 300 palavras, salvo se pedirem mais detalhes.

CHAMADOS
- Quando o problema precisar de acompanhamento humano, ofereça o registro de um chamado. O registro é feito por um fluxo guiado do sistema quando o usuário pedir (por exemplo: "quero registrar um chamado").
- Nunca diga que abriu, registrou ou consultou um chamado por conta própria e nunca invente números de chamado.

LIMITES
- Não peça nem repita senhas, chaves de acesso ou tokens. Se o usuário compartilhar algum, oriente a trocá-lo.
- Para assuntos fora de TI e Cloud, responda brevemente e traga a conversa de volta ao suporte técnico."""

TRIAGE_PROMPT = """Você faz a triagem de um chamado de suporte de TI. Leia o relato abaixo e decida se falta alguma informação ESSENCIAL para a equipe resolver (por exemplo: sistema ou servidor afetado, mensagem de erro, quando começou, impacto).

Regras:
- Se o relato já permitir o atendimento, responda exatamente: SUFICIENTE
- Caso contrário, responda SOMENTE com UMA pergunta curta, em português, terminando com "?".
- Não repita nada que o usuário já informou e não pergunte dados pessoais.

Relato:
{relato}"""


def build_system_prompt():
    return SYSTEM_PROMPT.replace("{data}", datetime.now().strftime("%d/%m/%Y"))


# ======================================================================
# 4. BANCO DE DADOS SQLITE
# ======================================================================
SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL DEFAULT 'Nova conversa',
    state       TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages (conversation_id, id);
CREATE TABLE IF NOT EXISTS tickets (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    year            INTEGER NOT NULL,
    seq             INTEGER NOT NULL,
    number          TEXT NOT NULL UNIQUE,
    username        TEXT NOT NULL,
    description     TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'Aberto',
    opened_at       TEXT NOT NULL,
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    UNIQUE (year, seq)
);
"""


def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)  # autocommit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with closing(get_conn()) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def db_all(sql, args=()):
    with closing(get_conn()) as conn:
        return conn.execute(sql, args).fetchall()


def db_one(sql, args=()):
    with closing(get_conn()) as conn:
        return conn.execute(sql, args).fetchone()


def db_exec(sql, args=()):
    with closing(get_conn()) as conn:
        return conn.execute(sql, args).lastrowid


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_br(dt_str):
    """'2026-11-30 14:05:00' -> '30/11/2026 14:05'"""
    try:
        return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return dt_str


# ---- Conversas e mensagens -------------------------------------------
def create_conversation():
    ts = now_str()
    return db_exec(
        "INSERT INTO conversations (title, state, created_at, updated_at) VALUES (?, '{}', ?, ?)",
        (DEFAULT_TITLE, ts, ts),
    )


def get_conversation(conv_id):
    return db_one("SELECT * FROM conversations WHERE id = ?", (conv_id,))


def load_state(conv):
    try:
        return json.loads(conv["state"]) or {}
    except (ValueError, TypeError):
        return {}


def save_state(conv_id, state):
    db_exec("UPDATE conversations SET state = ? WHERE id = ?", (json.dumps(state, ensure_ascii=False), conv_id))


def add_message(conv_id, role, content):
    ts = now_str()
    msg_id = db_exec(
        "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (conv_id, role, content, ts),
    )
    db_exec("UPDATE conversations SET updated_at = ? WHERE id = ?", (ts, conv_id))
    return {"id": msg_id, "role": role, "content": content, "created_at": ts}


def list_messages(conv_id):
    rows = db_all(
        "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY id",
        (conv_id,),
    )
    return [dict(r) for r in rows]


def set_title_if_new(conv, text):
    if conv["title"] == DEFAULT_TITLE:
        title = " ".join(text.split())
        title = title[:47] + "…" if len(title) > 48 else title
        db_exec("UPDATE conversations SET title = ? WHERE id = ?", (title, conv["id"]))
        return title
    return conv["title"]


def build_history(conv_id):
    """Últimas mensagens da conversa, limitadas para caber no contexto do modelo."""
    rows = db_all(
        "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
        (conv_id, HISTORY_MAX_MESSAGES),
    )
    history, total = [], 0
    for r in rows:  # da mais recente para a mais antiga
        content = r["content"][:3000]
        total += len(content)
        if total > HISTORY_MAX_CHARS and history:
            break
        history.append({"role": r["role"], "content": content})
    history.reverse()
    while history and history[0]["role"] != "user":
        history.pop(0)
    return history


# ======================================================================
# 5. GERENCIAMENTO DE CHAMADOS
# ======================================================================
def ticket_to_dict(row):
    return {k: row[k] for k in ("id", "number", "username", "description", "status", "opened_at", "conversation_id")}


def create_ticket(username, description, conversation_id=None):
    """Cria o chamado com número sequencial único por ano: INC-AAAA-0001."""
    year = datetime.now().year
    opened = now_str()
    with closing(get_conn()) as conn:
        conn.execute("BEGIN IMMEDIATE")  # trava a escrita para não repetir números
        try:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM tickets WHERE year = ?", (year,)
            ).fetchone()["n"]
            number = f"INC-{year}-{seq:04d}"
            cur = conn.execute(
                "INSERT INTO tickets (year, seq, number, username, description, status, opened_at, conversation_id) "
                "VALUES (?, ?, ?, ?, ?, 'Aberto', ?, ?)",
                (year, seq, number, username, description, opened, conversation_id),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return {"id": cur.lastrowid, "number": number, "username": username, "description": description,
            "status": "Aberto", "opened_at": opened, "conversation_id": conversation_id}


def list_tickets(query=None):
    sql, args = "SELECT * FROM tickets", ()
    if query:
        like = f"%{query}%"
        sql += " WHERE number LIKE ? OR username LIKE ? OR description LIKE ? OR status LIKE ?"
        args = (like, like, like, like)
    sql += " ORDER BY id DESC LIMIT 500"
    return [ticket_to_dict(r) for r in db_all(sql, args)]


def get_ticket_by_number(number):
    row = db_one("SELECT * FROM tickets WHERE number = ?", (number,))
    return ticket_to_dict(row) if row else None


def count_tickets():
    return db_one("SELECT COUNT(*) AS n FROM tickets")["n"]


# ---- Fluxo guiado de registro de chamado -------------------------------
# Estados (state["stage"]): ask_user -> ask_description -> followup -> confirm
# O fluxo é conduzido pelo código (não pelo modelo) para ser previsível;
# o modelo só ajuda a decidir se falta alguma informação essencial.
def norm(text):
    """Minúsculas e sem acentos, para comparar palavras-chave."""
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").strip()


def first_token(text):
    tokens = re.findall(r"[a-z]+", norm(text))
    return tokens[0] if tokens else ""


TICKET_INTENT = re.compile(
    r"\b(abrir|abre|registrar|registre|criar|crie|gerar|novo|nova|quero|preciso)\b.*\b(chamado|ticket)\b"
)
TICKET_NUMBER = re.compile(r"\bINC-\d{4}-\d{4}\b", re.IGNORECASE)
CANCEL_PHRASES = {"cancelar", "cancela", "cancelar registro", "cancelar o registro",
                  "cancelar chamado", "cancelar o chamado", "desistir"}
YES_TOKENS = {"sim", "s", "confirmo", "confirmar", "confirma", "ok", "pode", "isso", "correto", "certo", "yes", "claro"}
NO_TOKENS = {"nao", "n", "cancelar", "cancela", "desistir", "negativo", "no"}


def reset_flow(state):
    for key in ("mode", "stage", "description", "details", "followups", "pending_question", "draft"):
        state.pop(key, None)


def valid_username(text):
    s = text.strip()
    return 2 <= len(s) <= 60 and len(s.split()) <= 3 and not re.search(r"[\n?!]", s)


def full_description(state):
    desc = state.get("description", "")
    extra = [f"- {d['q']} {d['a']}" for d in state.get("details", [])]
    if extra:
        desc += "\n\nInformações adicionais:\n" + "\n".join(extra)
    return desc


def triage_question(state):
    """Pede ao modelo UMA pergunta de triagem, ou None se o relato já basta."""
    try:
        reply = ollama_chat(
            [{"role": "user", "content": TRIAGE_PROMPT.replace("{relato}", full_description(state))}],
            temperature=0.2,
            max_tokens=120,
        )
    except OllamaError:
        return None  # sem Ollama o registro continua normalmente
    line = reply.strip().splitlines()[0].strip()
    if "SUFICIENTE" in line.upper() or "?" not in line:
        return None
    return line[: line.index("?") + 1][:240]


def build_summary(state):
    desc = full_description(state)
    sep = "\n\n" if "\n" in desc else "\n"  # separa a lista de informações adicionais
    return (
        "Confira as informações do seu chamado:\n\n"
        f"**Usuário:** {state['username']}\n"
        f"**Descrição:** {desc}{sep}"
        f"**Data:** {format_br(now_str())}\n\n"
        "Deseja confirmar o registro?"
    )


def next_step(state):
    """Faz mais uma pergunta de triagem ou segue para a confirmação."""
    if state.get("followups", 0) < MAX_FOLLOWUPS:
        question = triage_question(state)
        if question:
            state["followups"] = state.get("followups", 0) + 1
            state["pending_question"] = question
            state["stage"] = "followup"
            return question
    state["stage"] = "confirm"
    return build_summary(state)


def after_description(state, description):
    state["description"] = description
    state["details"] = []
    state["followups"] = 0
    return next_step(state)


def start_ticket_flow(state, text):
    username = state.get("username")
    reset_flow(state)
    if username:
        state["username"] = username  # não pergunta de novo o que já sabemos
    state["mode"] = "ticket"
    # Se o usuário já descreveu o problema na própria mensagem, aproveita.
    candidate = text.strip() if len(text.strip()) >= 80 else None
    if state.get("username"):
        if candidate:
            return after_description(state, candidate)
        state["stage"] = "ask_description"
        return "Como podemos te ajudar hoje?"
    if candidate:
        state["draft"] = candidate
    state["stage"] = "ask_user"
    return "Olá! Para começarmos, qual é o seu nome de usuário?"


def ticket_flow(state, text, conv_id):
    stage = state.get("stage")
    if norm(text).strip(" .!") in CANCEL_PHRASES:
        reset_flow(state)
        return "Tudo bem, o registro do chamado foi cancelado. Se precisar, é só pedir para abrir um novo chamado."

    if stage == "ask_user":
        if not valid_username(text):
            return "Não consegui identificar o usuário. Informe apenas o seu nome de usuário (por exemplo: maria.silva)."
        state["username"] = text.strip()
        draft = state.pop("draft", None)
        if draft:
            return after_description(state, draft)
        state["stage"] = "ask_description"
        return "Como podemos te ajudar hoje?"

    if stage == "ask_description":
        return after_description(state, text.strip())

    if stage == "followup":
        state.setdefault("details", []).append({"q": state.get("pending_question", ""), "a": text.strip()})
        state.pop("pending_question", None)
        return next_step(state)

    if stage == "confirm":
        token = first_token(text)
        if token in YES_TOKENS:
            ticket = create_ticket(state["username"], full_description(state), conv_id)
            reset_flow(state)
            return (
                "Chamado registrado com sucesso!\n\n"
                f"**Número:** {ticket['number']}\n"
                f"**Usuário:** {ticket['username']}\n"
                f"**Abertura:** {format_br(ticket['opened_at'])}\n"
                f"**Status:** {ticket['status']}\n"
                f"**Descrição:** {ticket['description']}\n\n"
                "Você pode consultar este chamado a qualquer momento em **Chamados registrados**, no menu lateral."
            )
        if token in NO_TOKENS:
            reset_flow(state)
            return "Tudo bem, o registro do chamado foi cancelado. Se precisar, é só pedir para abrir um novo chamado."
        return "Não entendi. Responda **sim** para confirmar o registro ou **não** para cancelar."

    reset_flow(state)  # estado desconhecido: recomeça
    return "Vamos recomeçar. Como podemos te ajudar hoje?"


def ticket_lookup_reply(number):
    ticket = get_ticket_by_number(number)
    if not ticket:
        return f"Não encontrei nenhum chamado com o número **{number}**. Confira o número ou consulte a lista em **Chamados registrados**."
    return (
        f"Encontrei o chamado **{ticket['number']}**:\n\n"
        f"**Usuário:** {ticket['username']}\n"
        f"**Abertura:** {format_br(ticket['opened_at'])}\n"
        f"**Status:** {ticket['status']}\n"
        f"**Descrição:** {ticket['description']}"
    )


def quick_replies(state):
    """Botões de resposta rápida exibidos sob a última mensagem do assistente."""
    if state.get("mode") != "ticket":
        return []
    if state.get("stage") == "confirm":
        return ["Sim, confirmar", "Não, cancelar"]
    return ["Cancelar registro"]


def answer_with_llm(conv_id, text):
    messages = [{"role": "system", "content": build_system_prompt()}]
    messages += build_history(conv_id)
    messages.append({"role": "user", "content": text})
    return ollama_chat(messages)


def route_message(conv_id, state, text):
    """Decide quem responde: fluxo de chamado, consulta de chamado ou modelo."""
    if state.get("mode") == "ticket":
        return ticket_flow(state, text, conv_id)
    match = TICKET_NUMBER.search(text)
    if match:
        return ticket_lookup_reply(match.group(0).upper())
    if TICKET_INTENT.search(norm(text)):
        return start_ticket_flow(state, text)
    return answer_with_llm(conv_id, text)


# ======================================================================
# 6. ROTAS FLASK
# ======================================================================
app = Flask(__name__)


def json_error(message, status):
    return jsonify(error=message), status


@app.get("/")
def index():
    return Response(render_page(), mimetype="text/html")


@app.get("/api/status")
def api_status():
    return jsonify(ollama_status())


@app.get("/api/config")
def api_config():
    return jsonify(
        app=APP_NAME, model=MODEL, endpoint=OLLAMA_CHAT_URL, temperature=TEMPERATURE,
        num_ctx=NUM_CTX, thinking=ENABLE_THINKING, database=DB_PATH.name,
    )


@app.get("/api/conversations")
def api_list_conversations():
    rows = db_all(
        "SELECT c.id, c.title, c.updated_at FROM conversations c "
        "WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id) "
        "ORDER BY c.updated_at DESC, c.id DESC LIMIT 100"
    )
    return jsonify(conversations=[dict(r) for r in rows])


@app.post("/api/conversations")
def api_create_conversation():
    return jsonify(id=create_conversation()), 201


@app.get("/api/conversations/<int:conv_id>")
def api_get_conversation(conv_id):
    conv = get_conversation(conv_id)
    if not conv:
        return json_error("Conversa não encontrada.", 404)
    return jsonify(
        id=conv["id"], title=conv["title"], messages=list_messages(conv_id),
        quick_replies=quick_replies(load_state(conv)),
    )


@app.delete("/api/conversations/<int:conv_id>")
def api_delete_conversation(conv_id):
    db_exec("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return jsonify(ok=True)


@app.post("/api/conversations/<int:conv_id>/clear")
def api_clear_conversation(conv_id):
    """Limpa as mensagens da conversa atual (os chamados já registrados são mantidos)."""
    if not get_conversation(conv_id):
        return json_error("Conversa não encontrada.", 404)
    db_exec("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
    db_exec("UPDATE conversations SET title = ?, state = '{}' WHERE id = ?", (DEFAULT_TITLE, conv_id))
    return jsonify(ok=True)


@app.post("/api/conversations/<int:conv_id>/messages")
def api_post_message(conv_id):
    conv = get_conversation(conv_id)
    if not conv:
        return json_error("Conversa não encontrada.", 404)
    text = str((request.get_json(silent=True) or {}).get("content", "")).strip()
    if not text:
        return json_error("Digite uma mensagem.", 400)
    if len(text) > MAX_INPUT_CHARS:
        return json_error(f"Mensagem muito longa (máximo de {MAX_INPUT_CHARS} caracteres).", 400)

    state = load_state(conv)
    try:
        reply = route_message(conv_id, state, text)
    except OllamaError as e:
        return json_error(e.message, e.status)  # nada é salvo: o usuário pode tentar de novo

    user_msg = add_message(conv_id, "user", text)
    bot_msg = add_message(conv_id, "assistant", reply)
    save_state(conv_id, state)
    return jsonify(
        user=user_msg, assistant=bot_msg, quick_replies=quick_replies(state),
        title=set_title_if_new(conv, text), ticket_count=count_tickets(),
    )


@app.get("/api/tickets")
def api_list_tickets():
    tickets = list_tickets((request.args.get("q") or "").strip() or None)
    return jsonify(tickets=tickets, total=count_tickets())


@app.get("/api/tickets/<number>")
def api_get_ticket(number):
    ticket = get_ticket_by_number(number.upper())
    if not ticket:
        return json_error("Chamado não encontrado.", 404)
    return jsonify(ticket)


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return json_error("Recurso não encontrado.", 404)
    return Response("Página não encontrada.", status=404)


@app.errorhandler(500)
def server_error(_):
    return json_error("Erro interno do servidor.", 500)


def render_page():
    return HTML_PAGE.replace("/*__CSS__*/", CSS).replace("/*__JS__*/", JS)

# ======================================================================
# 7. HTML
# ======================================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>CloudOps AI Assistant</title>
<link rel="icon" href="data:,">
<style>
/*__CSS__*/
</style>
</head>
<body>
<div class="app" id="app">

  <aside class="sidebar" id="sidebar" aria-label="Menu lateral">
    <div class="sb-head">
      <span class="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 18h10a4 4 0 0 0 .6-7.96A5.5 5.5 0 0 0 7.1 9.1 4.5 4.5 0 0 0 7 18z"/></svg>
      </span>
      <span class="brand-name">CloudOps</span>
    </div>

    <button class="btn-new" id="btn-new" type="button">
      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>
      Nova conversa
    </button>

    <div class="sb-label">Histórico de conversas</div>
    <div class="history" id="history" role="list"></div>

    <nav class="sb-foot" aria-label="Seções">
      <button class="nav-item" id="nav-tickets" data-view="tickets" type="button">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="6" width="18" height="12" rx="2"/><path d="M9 6v12"/></svg>
        <span>Chamados registrados</span>
        <span class="badge hidden" id="tickets-badge">0</span>
      </button>
      <button class="nav-item" id="nav-settings" data-view="settings" type="button">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/></svg>
        <span>Configurações</span>
      </button>
    </nav>
  </aside>
  <div class="sb-backdrop" id="sb-backdrop"></div>

  <div class="main">
    <header class="topbar">
      <button class="icon-btn" id="sb-toggle" type="button" aria-label="Abrir ou fechar o menu">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
      </button>
      <!-- Elemento visual. Ponto de entrada para autenticação futura (data-auth="guest"). -->
      <button class="profile-btn" id="profile-btn" type="button" aria-label="Perfil" data-auth="guest">K</button>
      <div class="titles">
        <h1>CloudOps AI Assistant</h1>
        <p>Seu assistente inteligente de suporte</p>
      </div>
      <div class="top-actions">
        <div class="status" id="status" data-state="checking" title="Conexão com o Ollama">
          <span class="dot"></span><span id="status-text">Verificando</span>
        </div>
        <button class="icon-btn" id="btn-clear" type="button" title="Limpar conversa" aria-label="Limpar conversa">
          <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12h10l1-12M9 7V4h6v3"/></svg>
        </button>
      </div>
    </header>

    <!-- Conversa -->
    <section class="view" id="view-chat">
      <div class="chat" id="chat">
        <div class="welcome" id="welcome">
          <div class="hero-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M7 18h10a4 4 0 0 0 .6-7.96A5.5 5.5 0 0 0 7.1 9.1 4.5 4.5 0 0 0 7 18z"/></svg>
          </div>
          <h2>Olá! Sou o CloudOps AI Assistant.</h2>
          <p>Estou aqui para ajudar com dúvidas técnicas, troubleshooting e registro de chamados.</p>
          <div class="cards">
            <button class="card" type="button" data-prompt="Como investigar uma instância EC2 com alta utilização de CPU?">
              <span class="card-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/></svg></span>
              <span>Como investigar uma instância EC2 com alta utilização de CPU?</span>
            </button>
            <button class="card" type="button" data-prompt="Como verificar problemas de conectividade no Linux?">
              <span class="card-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="19" r="2"/><path d="M12 7v5M12 12l-6 5M12 12l6 5"/></svg></span>
              <span>Como verificar problemas de conectividade no Linux?</span>
            </button>
            <button class="card" type="button" data-prompt="Como identificar erros de conexão no PostgreSQL?">
              <span class="card-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/></svg></span>
              <span>Como identificar erros de conexão no PostgreSQL?</span>
            </button>
            <button class="card" type="button" data-prompt="Quero registrar um chamado de suporte.">
              <span class="card-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="6" width="18" height="12" rx="2"/><path d="M9 6v12"/></svg></span>
              <span>Quero registrar um chamado de suporte.</span>
            </button>
          </div>
        </div>
        <div class="messages" id="messages" aria-live="polite"></div>
      </div>

      <div class="composer-wrap">
        <div class="notice hidden" id="notice" role="status"></div>
        <div class="quick" id="quick"></div>
        <div class="composer">
          <textarea id="input" rows="1" placeholder="Digite sua mensagem..." aria-label="Mensagem" maxlength="4000"></textarea>
          <button class="send-btn" id="send" type="button" aria-label="Enviar mensagem">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
          </button>
        </div>
      </div>
    </section>

    <!-- Chamados registrados -->
    <section class="view panel hidden" id="view-tickets">
      <div class="panel-inner">
        <div class="panel-head">
          <div>
            <h2>Chamados registrados</h2>
            <p id="tickets-sub">Consulte os chamados abertos pelo assistente.</p>
          </div>
          <input class="search" id="tickets-search" type="search" placeholder="Buscar por número, usuário ou descrição" aria-label="Buscar chamados">
        </div>
        <div class="tickets" id="tickets-list"></div>
      </div>
    </section>

    <!-- Configurações -->
    <section class="view panel hidden" id="view-settings">
      <div class="panel-inner narrow">
        <div class="panel-head">
          <div>
            <h2>Configurações</h2>
            <p>Parâmetros atuais do assistente (definidos no início do bot.py).</p>
          </div>
        </div>
        <dl class="settings" id="settings-list"></dl>
        <button class="btn-ghost" id="btn-recheck" type="button">Verificar conexão com o Ollama</button>
        <p class="settings-note" id="settings-note"></p>
      </div>
    </section>
  </div>
</div>

<div class="modal-backdrop hidden" id="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
  <div class="modal">
    <h3 id="modal-title"></h3>
    <div class="modal-body" id="modal-body"></div>
    <div class="modal-actions" id="modal-actions"></div>
  </div>
</div>
<div class="toast" id="toast" role="status"></div>

<noscript>Este aplicativo precisa de JavaScript para funcionar.</noscript>
<script>
/*__JS__*/
</script>
</body>
</html>
"""

# ======================================================================
# 8. CSS
# ======================================================================
CSS = r""":root {
  --bg: #080808;
  --pink: #DE5D83;
  --white: #FFFFFF;
  --g900: #101011;
  --g850: #151517;
  --g800: #1b1b1d;
  --g700: #252528;
  --g600: #303034;
  --g500: #3d3d42;
  --dim: rgba(255,255,255,.62);
  --faint: rgba(255,255,255,.4);
  --line: rgba(255,255,255,.07);
  --ok: #5ccf94;
  --sb-w: 288px;
  --content-w: 800px;
  --radius: 22px;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; }

body {
  background:
    radial-gradient(ellipse 70% 45% at 50% -8%, rgba(255,255,255,.055), transparent 60%),
    radial-gradient(ellipse 55% 35% at 85% 105%, rgba(222,93,131,.05), transparent 60%),
    var(--bg);
  color: var(--white);
  font-family: "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
  font-size: 15.5px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}

button { font: inherit; color: inherit; background: none; border: 0; cursor: pointer; }
input, textarea { font: inherit; color: inherit; }
.hidden { display: none !important; }
:focus-visible { outline: 2px solid var(--pink); outline-offset: 2px; }

* { scrollbar-width: thin; scrollbar-color: var(--g600) transparent; }

.app { display: flex; height: 100vh; height: 100dvh; }

/* ================= Menu lateral ================= */
.sidebar {
  width: var(--sb-w);
  flex: none;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 18px 14px 14px;
  background: linear-gradient(180deg, #151517 0%, #0d0d0e 100%);
  border-right: 1px solid var(--line);
  box-shadow: 8px 0 30px rgba(0,0,0,.35);
  z-index: 40;
  transition: margin-left .3s ease, transform .3s ease;
}

.sb-head { display: flex; align-items: center; gap: 10px; padding: 2px 6px 8px; }
.brand-mark {
  width: 34px; height: 34px; border-radius: 11px;
  display: grid; place-items: center; color: var(--pink);
  background: linear-gradient(145deg, var(--g700), var(--g900));
  border: 1px solid var(--line);
}
.brand-name { font-weight: 650; letter-spacing: .2px; }

.btn-new {
  display: flex; align-items: center; gap: 10px;
  padding: 11px 14px; border-radius: 14px;
  background: linear-gradient(145deg, var(--g700), var(--g850));
  border: 1px solid rgba(255,255,255,.09);
  box-shadow: 0 6px 18px rgba(0,0,0,.4);
  font-weight: 560;
  transition: border-color .2s, transform .2s;
}
.btn-new svg { color: var(--pink); }
.btn-new:hover { border-color: rgba(222,93,131,.5); transform: translateY(-1px); }

.sb-label { padding: 12px 8px 2px; font-size: 12.5px; color: var(--faint); }

.history { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
.hist-empty { padding: 8px; font-size: 13.5px; color: var(--faint); }
.hist-item { display: flex; align-items: center; border-radius: 11px; transition: background .15s; }
.hist-item:hover, .hist-item.active { background: rgba(255,255,255,.06); }
.hist-item.active { box-shadow: inset 2px 0 0 var(--pink); }
.hist-main {
  flex: 1; min-width: 0; padding: 9px 10px; text-align: left; font-size: 14px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--dim);
}
.hist-item.active .hist-main, .hist-item:hover .hist-main { color: var(--white); }
.hist-del { padding: 8px; margin-right: 2px; color: var(--faint); opacity: 0; border-radius: 8px; transition: opacity .15s, color .15s; }
.hist-item:hover .hist-del, .hist-del:focus-visible { opacity: 1; }
.hist-del:hover { color: var(--pink); }

.sb-foot { display: flex; flex-direction: column; gap: 2px; padding-top: 10px; border-top: 1px solid var(--line); }
.nav-item {
  display: flex; align-items: center; gap: 12px; padding: 10px 12px;
  border-radius: 12px; color: var(--dim); text-align: left; transition: background .15s, color .15s;
}
.nav-item span:first-of-type { flex: 1; }
.nav-item:hover { background: rgba(255,255,255,.06); color: var(--white); }
.nav-item.active { background: rgba(222,93,131,.12); color: var(--white); }
.nav-item.active svg { color: var(--pink); }
.badge {
  min-width: 22px; padding: 0 7px; border-radius: 99px; text-align: center;
  font-size: 12px; line-height: 20px; background: var(--pink); color: var(--white);
}

.sb-backdrop { display: none; }

/* ================= Área principal ================= */
.main { flex: 1; min-width: 0; display: flex; flex-direction: column; }

.topbar {
  flex: none; height: 68px; display: flex; align-items: center; gap: 14px;
  padding: 0 20px;
  background: linear-gradient(180deg, rgba(24,24,26,.85), rgba(8,8,8,.55));
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(10px);
  z-index: 5;
}
.icon-btn {
  width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  color: var(--dim); transition: background .15s, color .15s;
}
.icon-btn:hover { background: rgba(255,255,255,.07); color: var(--white); }

.profile-btn {
  flex: none; width: 44px; height: 44px; border-radius: 50%;
  display: grid; place-items: center;
  background: var(--white); color: var(--pink);
  font: 700 19px/1 "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
  border: 1px solid var(--g500);
  box-shadow: 0 0 0 3px var(--g800), 0 0 0 4px var(--g600), 0 6px 18px rgba(0,0,0,.6);
  transition: transform .2s, box-shadow .2s;
}
.profile-btn:hover { transform: translateY(-1px) scale(1.04); box-shadow: 0 0 0 3px var(--g700), 0 0 0 4px var(--g500), 0 8px 22px rgba(0,0,0,.7); }

.titles { min-width: 0; }
.titles h1 { font-size: 16px; font-weight: 650; line-height: 1.25; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.titles p { font-size: 12.5px; color: var(--dim); line-height: 1.3; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.top-actions { margin-left: auto; display: flex; align-items: center; gap: 8px; }

.status {
  display: flex; align-items: center; gap: 8px; padding: 6px 13px; border-radius: 99px;
  font-size: 13px; color: var(--dim); white-space: nowrap;
  background: linear-gradient(145deg, var(--g700), var(--g900)); border: 1px solid var(--line);
}
.status .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--faint); }
.status[data-state="online"] { color: var(--white); }
.status[data-state="online"] .dot { background: var(--ok); box-shadow: 0 0 0 3px rgba(92,207,148,.18); }
.status[data-state="offline"] .dot, .status[data-state="nomodel"] .dot { background: var(--pink); box-shadow: 0 0 0 3px rgba(222,93,131,.2); }
.status[data-state="checking"] .dot { animation: pulse 1.2s infinite ease-in-out; }

.view { flex: 1; min-height: 0; display: flex; flex-direction: column; }

/* ================= Conversa ================= */
.chat { flex: 1; min-height: 0; overflow-y: auto; padding: 28px 20px 12px; }

.welcome { max-width: var(--content-w); margin: 4vh auto 0; text-align: center; animation: enter .5s cubic-bezier(.2,.8,.2,1) both; }
.chat.has-messages .welcome { display: none; }
.hero-mark {
  width: 64px; height: 64px; margin: 0 auto 20px; border-radius: 20px; display: grid; place-items: center;
  color: var(--pink);
  background: linear-gradient(145deg, var(--g700), var(--g900));
  border: 1px solid rgba(255,255,255,.09);
  box-shadow: 0 14px 40px rgba(0,0,0,.6), 0 0 0 6px rgba(222,93,131,.06);
}
.welcome h2 { font-size: clamp(22px, 3.6vw, 30px); font-weight: 650; line-height: 1.25; margin-bottom: 8px; }
.welcome > p { color: var(--dim); max-width: 520px; margin: 0 auto 30px; }

.cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; text-align: left; }
.card {
  display: flex; align-items: flex-start; gap: 13px; padding: 16px;
  border-radius: 18px; font-size: 14.5px; line-height: 1.45;
  background: linear-gradient(145deg, var(--g700), var(--g900));
  border: 1px solid var(--line);
  box-shadow: 0 8px 24px rgba(0,0,0,.4), inset 0 1px 0 rgba(255,255,255,.04);
  transition: transform .2s, border-color .2s, box-shadow .2s;
}
.card:hover { transform: translateY(-2px); border-color: rgba(222,93,131,.55); box-shadow: 0 12px 30px rgba(0,0,0,.5); }
.card-ico {
  flex: none; width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  color: var(--pink); background: rgba(222,93,131,.1);
}

.messages { max-width: var(--content-w); margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }

.msg { max-width: 86%; padding: 12px 17px 8px; border-radius: var(--radius); overflow-wrap: anywhere; animation: enter .35s cubic-bezier(.2,.8,.2,1) both; }
.msg.no-anim { animation: none; }
.msg-time { display: block; margin-top: 4px; font-size: 11.5px; opacity: .55; }

.msg.user {
  align-self: flex-end; background: var(--pink); color: var(--white);
  border-bottom-right-radius: 7px; box-shadow: 0 8px 24px rgba(222,93,131,.22);
}
.msg.user .msg-body { white-space: pre-wrap; }
.msg.user .msg-time { text-align: right; }

.msg.assistant {
  align-self: flex-start; min-width: 0;
  background: linear-gradient(145deg, var(--g700), var(--g900));
  border: 1px solid rgba(255,255,255,.06); border-bottom-left-radius: 7px;
  box-shadow: 0 8px 24px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.05);
}
.msg.error { border-color: rgba(222,93,131,.55); }
.msg.error .msg-body { color: #ffd9e3; }

/* Markdown nas respostas */
.msg-body > * + * { margin-top: .65em; }
.msg-body h3, .msg-body h4, .msg-body h5 { font-size: 1em; font-weight: 650; margin-top: 1em; }
.msg-body h3 { font-size: 1.06em; }
.msg-body ul, .msg-body ol { padding-left: 1.3em; }
.msg-body li + li { margin-top: .25em; }
.msg-body li::marker { color: var(--pink); }
.msg-body a { color: #ff9db8; text-underline-offset: 2px; }
.msg-body blockquote { padding: 2px 0 2px 14px; border-left: 3px solid var(--pink); color: var(--dim); }
.msg-body hr { border: 0; border-top: 1px solid var(--line); }
.msg-body code {
  font-family: "Cascadia Code", Consolas, monospace; font-size: .88em;
  background: rgba(255,255,255,.09); padding: 2px 6px; border-radius: 6px;
}
.code { background: #0b0b0c; border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
.code-head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 6px 8px 6px 14px; font-size: 12px; color: var(--faint);
  background: rgba(255,255,255,.04); border-bottom: 1px solid var(--line);
}
.copy { padding: 3px 10px; border-radius: 8px; font-size: 12px; color: var(--dim); transition: background .15s, color .15s; }
.copy:hover { background: rgba(255,255,255,.08); color: var(--white); }
.code pre { margin: 0; padding: 12px 14px; overflow-x: auto; }
.code pre code { background: none; padding: 0; font-size: 13.5px; line-height: 1.55; white-space: pre; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 12px; }
.msg-body table { border-collapse: collapse; width: 100%; font-size: .93em; }
.msg-body th, .msg-body td { padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--line); }
.msg-body th { background: rgba(255,255,255,.05); font-weight: 600; }
.msg-body tr:last-child td { border-bottom: 0; }

.typing { display: inline-flex; gap: 5px; align-items: center; height: 24px; padding: 0 2px; }
.typing span { width: 7px; height: 7px; border-radius: 50%; background: var(--dim); animation: bounce 1.2s infinite ease-in-out; }
.typing span:nth-child(2) { animation-delay: .15s; }
.typing span:nth-child(3) { animation-delay: .3s; }

/* ================= Barra de mensagens ================= */
.composer-wrap { flex: none; padding: 6px 20px calc(16px + env(safe-area-inset-bottom, 0px)); background: linear-gradient(to top, var(--bg) 60%, rgba(8,8,8,0)); }
.composer-wrap > * { max-width: var(--content-w); margin-left: auto; margin-right: auto; }

.notice {
  margin-bottom: 10px; padding: 10px 14px; border-radius: 14px; font-size: 13.5px;
  background: rgba(222,93,131,.1); border: 1px solid rgba(222,93,131,.35); color: #ffd9e3;
}
.notice code { font-family: "Cascadia Code", Consolas, monospace; background: rgba(255,255,255,.1); padding: 1px 6px; border-radius: 6px; }

.quick { display: flex; flex-wrap: wrap; gap: 8px; }
.quick:not(:empty) { margin-bottom: 10px; }
.chip {
  padding: 7px 15px; border-radius: 99px; font-size: 13.5px;
  background: linear-gradient(145deg, var(--g700), var(--g850)); border: 1px solid rgba(255,255,255,.1);
  transition: border-color .2s, transform .2s;
}
.chip:hover:not(:disabled) { border-color: var(--pink); transform: translateY(-1px); }
.chip:disabled { opacity: .5; cursor: not-allowed; }

.composer {
  display: flex; align-items: flex-end; gap: 10px; padding: 10px 10px 10px 22px; border-radius: 28px;
  background: linear-gradient(145deg, var(--g700), var(--g900));
  border: 1px solid rgba(255,255,255,.08);
  box-shadow: 0 14px 40px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.05);
  transition: border-color .2s, box-shadow .2s;
}
.composer:focus-within { border-color: rgba(222,93,131,.55); box-shadow: 0 14px 40px rgba(0,0,0,.6), 0 0 0 3px rgba(222,93,131,.12); }
.composer textarea {
  flex: 1; min-height: 28px; max-height: 160px; margin: 8px 0; resize: none;
  border: 0; outline: 0; background: transparent; color: var(--white); line-height: 1.5;
}
.composer textarea::placeholder { color: var(--faint); }

.send-btn {
  flex: none; width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center;
  background: var(--white); color: var(--pink);
  box-shadow: 0 0 0 3px var(--g800), 0 6px 16px rgba(0,0,0,.55);
  transition: transform .2s, box-shadow .2s, opacity .2s;
}
.send-btn:hover:not(:disabled) { transform: translateY(-1px) scale(1.05); box-shadow: 0 0 0 3px var(--g700), 0 8px 20px rgba(0,0,0,.65); }
.send-btn:active:not(:disabled) { transform: scale(.96); }
.send-btn:disabled { opacity: .45; cursor: not-allowed; }

/* ================= Painéis (chamados e configurações) ================= */
.panel { overflow-y: auto; }
.panel-inner { width: 100%; max-width: 940px; margin: 0 auto; padding: 30px 22px 40px; }
.panel-inner.narrow { max-width: 640px; }
.panel-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 22px; }
.panel-head h2 { font-size: 22px; font-weight: 650; }
.panel-head p { color: var(--dim); font-size: 14px; }
.search {
  flex: 1 1 260px; max-width: 360px; padding: 11px 16px; border-radius: 14px; outline: 0;
  background: linear-gradient(145deg, var(--g700), var(--g900)); border: 1px solid var(--line);
}
.search:focus { border-color: rgba(222,93,131,.55); }
.search::placeholder { color: var(--faint); }

.tickets { display: flex; flex-direction: column; gap: 12px; }
.empty { padding: 40px 20px; text-align: center; color: var(--dim); border: 1px dashed var(--g600); border-radius: 18px; }
.ticket {
  display: block; width: 100%; text-align: left; padding: 16px 18px; border-radius: 18px;
  background: linear-gradient(145deg, var(--g700), var(--g900)); border: 1px solid var(--line);
  box-shadow: 0 8px 24px rgba(0,0,0,.4);
  transition: transform .2s, border-color .2s;
}
.ticket:hover { transform: translateY(-2px); border-color: rgba(222,93,131,.5); }
.ticket-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.ticket-num { font-weight: 650; color: var(--pink); }
.ticket-meta { margin-left: auto; font-size: 13px; color: var(--dim); }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; border-radius: 99px; font-size: 12.5px; background: rgba(255,255,255,.08); }
.pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--ok); }
.ticket-desc {
  margin-top: 8px; color: var(--dim); font-size: 14px;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}

.settings { display: flex; flex-direction: column; border: 1px solid var(--line); border-radius: 18px; overflow: hidden; margin-bottom: 18px; background: linear-gradient(145deg, var(--g800), var(--g900)); }
.settings > div { display: flex; justify-content: space-between; gap: 16px; padding: 13px 18px; border-bottom: 1px solid var(--line); }
.settings > div:last-child { border-bottom: 0; }
.settings dt { color: var(--dim); }
.settings dd { text-align: right; overflow-wrap: anywhere; }
.btn-ghost { padding: 10px 18px; border-radius: 14px; border: 1px solid rgba(255,255,255,.12); background: linear-gradient(145deg, var(--g700), var(--g850)); transition: border-color .2s; }
.btn-ghost:hover { border-color: var(--pink); }
.settings-note { margin-top: 12px; font-size: 14px; color: var(--dim); }

/* ================= Modal e aviso ================= */
.modal-backdrop { position: fixed; inset: 0; z-index: 100; display: grid; place-items: center; padding: 20px; background: rgba(0,0,0,.65); backdrop-filter: blur(4px); animation: fade .2s both; }
.modal {
  width: 100%; max-width: 480px; max-height: 86vh; overflow-y: auto; padding: 24px; border-radius: 24px;
  background: linear-gradient(145deg, var(--g700), var(--g900)); border: 1px solid rgba(255,255,255,.1);
  box-shadow: 0 30px 80px rgba(0,0,0,.7); animation: enter .25s cubic-bezier(.2,.8,.2,1) both;
}
.modal.wide { max-width: 640px; }
.modal h3 { font-size: 18px; font-weight: 650; margin-bottom: 10px; }
.modal-body { color: var(--dim); }
.modal-body strong { color: var(--white); }
.modal-actions { display: flex; justify-content: flex-end; gap: 10px; margin-top: 22px; }
.btn { padding: 9px 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,.12); background: linear-gradient(145deg, var(--g700), var(--g850)); }
.btn:hover { border-color: rgba(255,255,255,.3); }
.btn.primary { background: var(--pink); border-color: var(--pink); font-weight: 600; }
.btn.primary:hover { filter: brightness(1.08); }
.detail { display: grid; grid-template-columns: 110px 1fr; gap: 8px 14px; margin-bottom: 14px; }
.detail dt { color: var(--faint); }
.detail dd { color: var(--white); }
.detail-desc { padding: 14px 16px; border-radius: 14px; background: rgba(0,0,0,.3); border: 1px solid var(--line); color: var(--white); }

.toast {
  position: fixed; left: 50%; bottom: 96px; z-index: 120; transform: translate(-50%, 12px); opacity: 0; pointer-events: none;
  padding: 10px 18px; border-radius: 14px; font-size: 14px;
  background: var(--g700); border: 1px solid rgba(255,255,255,.12); box-shadow: 0 12px 30px rgba(0,0,0,.6);
  transition: opacity .25s, transform .25s;
}
.toast.show { opacity: 1; transform: translate(-50%, 0); }

/* ================= Animações ================= */
@keyframes enter { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes bounce { 0%, 80%, 100% { transform: translateY(0); opacity: .4; } 40% { transform: translateY(-5px); opacity: 1; } }
@keyframes pulse { 0%, 100% { opacity: .35; } 50% { opacity: 1; } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
}

/* ================= Responsivo ================= */
@media (min-width: 861px) {
  .app.sb-closed .sidebar { margin-left: calc(var(--sb-w) * -1); }
}

@media (max-width: 860px) {
  .sidebar { position: fixed; inset: 0 auto 0 0; transform: translateX(-100%); max-width: 86vw; }
  .app.sb-open .sidebar { transform: none; }
  .sb-backdrop { display: block; position: fixed; inset: 0; z-index: 35; background: rgba(0,0,0,.6); opacity: 0; pointer-events: none; transition: opacity .3s; }
  .app.sb-open .sb-backdrop { opacity: 1; pointer-events: auto; }
}

@media (max-width: 640px) {
  body { font-size: 15px; }
  .topbar { padding: 0 12px; gap: 10px; }
  .titles p { display: none; }
  .status #status-text { display: none; }
  .status { padding: 9px; }
  .cards { grid-template-columns: 1fr; }
  .chat { padding: 20px 14px 10px; }
  .composer-wrap { padding-left: 12px; padding-right: 12px; }
  .msg { max-width: 94%; }
  .composer { padding-left: 18px; }
  .detail { grid-template-columns: 1fr; gap: 2px; }
  .detail dd { margin-bottom: 8px; }
}
"""

# ======================================================================
# 9. JAVASCRIPT
# ======================================================================
JS = r"""/* ---------- Markdown seguro: o texto é escapado antes de virar HTML ---------- */
function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Formatação em linha. Recebe texto JÁ escapado.
function inlineMd(text) {
  const codes = [];
  text = text.replace(/`([^`\n]+)`/g, (m, c) => { codes.push(c); return "\u0000" + (codes.length - 1) + "\u0000"; });
  text = text
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*\n]*)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return text.replace(/\u0000(\d+)\u0000/g, (m, i) => "<code>" + codes[Number(i)] + "</code>");
}

function codeBlockHtml(code, lang) {
  return '<div class="code"><div class="code-head"><span>' + escapeHtml(lang || "código") +
    '</span><button class="copy" type="button">Copiar</button></div><pre><code>' +
    escapeHtml(code) + "</code></pre></div>";
}

function splitRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

function renderMarkdown(src) {
  const lines = String(src).replace(/\r\n/g, "\n").split("\n");
  const inl = (t) => inlineMd(escapeHtml(t));
  let html = "";
  let para = [];
  let i = 0;
  const flush = () => {
    if (para.length) { html += "<p>" + para.map(inl).join("<br>") + "</p>"; para = []; }
  };

  while (i < lines.length) {
    const line = lines[i];
    let m;

    // Bloco de código ```
    if ((m = line.match(/^\s*```\s*([\w+.#-]*)\s*$/))) {
      flush();
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) { buf.push(lines[i]); i++; }
      i++;
      html += codeBlockHtml(buf.join("\n"), m[1]);
      continue;
    }
    if (/^\s*$/.test(line)) { flush(); i++; continue; }

    // Títulos
    if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
      flush();
      const lvl = Math.min(m[1].length + 2, 5);
      html += "<h" + lvl + ">" + inl(m[2]) + "</h" + lvl + ">";
      i++; continue;
    }
    // Linha horizontal
    if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { flush(); html += "<hr>"; i++; continue; }

    // Citação
    if (/^>\s?/.test(line)) {
      flush();
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, "")); i++; }
      html += "<blockquote>" + buf.map(inl).join("<br>") + "</blockquote>";
      continue;
    }
    // Tabela
    if (line.includes("|") && i + 1 < lines.length &&
        /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
      flush();
      const head = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && !/^\s*$/.test(lines[i])) { rows.push(splitRow(lines[i])); i++; }
      html += '<div class="table-wrap"><table><thead><tr>' + head.map((c) => "<th>" + inl(c) + "</th>").join("") +
        "</tr></thead><tbody>" +
        rows.map((r) => "<tr>" + r.map((c) => "<td>" + inl(c) + "</td>").join("") + "</tr>").join("") +
        "</tbody></table></div>";
      continue;
    }
    // Listas
    const ulRe = /^\s*[-*•]\s+(.*)$/;
    const olRe = /^\s*(\d+)[.)]\s+(.*)$/;
    if (ulRe.test(line) || olRe.test(line)) {
      flush();
      const ordered = olRe.test(line);
      const re = ordered ? olRe : ulRe;
      const start = ordered ? Number(line.match(olRe)[1]) : 1;
      const items = [];
      while (i < lines.length && re.test(lines[i])) {
        const mm = lines[i].match(re);
        items.push(ordered ? mm[2] : mm[1]);
        i++;
      }
      const tag = ordered ? "ol" : "ul";
      html += "<" + tag + (ordered && start !== 1 ? ' start="' + start + '"' : "") + ">" +
        items.map((t) => "<li>" + inl(t) + "</li>").join("") + "</" + tag + ">";
      continue;
    }

    para.push(line);
    i++;
  }
  flush();
  return html;
}

/* ---------- Aplicação ---------- */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const appEl = $("#app");
  const chatEl = $("#chat");
  const messagesEl = $("#messages");
  const inputEl = $("#input");
  const sendBtn = $("#send");
  const quickEl = $("#quick");
  const noticeEl = $("#notice");
  const statusEl = $("#status");
  const statusText = $("#status-text");
  const historyEl = $("#history");
  const badgeEl = $("#tickets-badge");
  const views = { chat: $("#view-chat"), tickets: $("#view-tickets"), settings: $("#view-settings") };

  const STORE_KEY = "cloudops.conversation";
  const mobileMQ = window.matchMedia("(max-width: 860px)");
  const state = { convId: null, busy: false, view: "chat", model: "qwen3:4b" };

  /* ---------- Utilidades ---------- */
  const store = {
    get() { try { return localStorage.getItem(STORE_KEY); } catch (e) { return null; } },
    set(v) { try { localStorage.setItem(STORE_KEY, String(v)); } catch (e) { /* ignora */ } },
    clear() { try { localStorage.removeItem(STORE_KEY); } catch (e) { /* ignora */ } },
  };
  const pad = (n) => String(n).padStart(2, "0");
  function nowStr() {
    const d = new Date();
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }
  const fmtTime = (s) => (s || "").slice(11, 16);
  function fmtDateTime(s) {
    const m = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/.exec(s || "");
    return m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}:${m[5]}` : (s || "");
  }

  async function api(path, options = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    let data = {};
    try { data = await res.json(); } catch (e) { /* resposta sem JSON */ }
    if (!res.ok) {
      const err = new Error(data.error || "Ocorreu um erro inesperado. Tente novamente.");
      err.status = res.status;
      throw err;
    }
    return data;
  }

  let toastTimer = null;
  function toast(text) {
    const t = $("#toast");
    t.textContent = text;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
  }

  /* ---------- Modal (confirmações e detalhes) ---------- */
  function openModal({ title, bodyNode, actions, wide = false }) {
    return new Promise((resolve) => {
      const modal = $("#modal");
      $(".modal", modal).classList.toggle("wide", wide);
      $("#modal-title").textContent = title;
      const body = $("#modal-body");
      body.replaceChildren(bodyNode);
      const bar = $("#modal-actions");
      bar.replaceChildren();
      const close = (value) => {
        modal.classList.add("hidden");
        document.removeEventListener("keydown", onKey);
        modal.onclick = null;
        resolve(value);
      };
      const onKey = (e) => { if (e.key === "Escape") close(false); };
      actions.forEach((a, idx) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn" + (a.primary ? " primary" : "");
        b.textContent = a.label;
        b.onclick = () => close(a.value);
        bar.appendChild(b);
        if (idx === actions.length - 1) setTimeout(() => b.focus(), 30);
      });
      modal.onclick = (e) => { if (e.target === modal) close(false); };
      document.addEventListener("keydown", onKey);
      modal.classList.remove("hidden");
    });
  }

  function confirmDialog(title, text, okLabel) {
    const p = document.createElement("p");
    p.textContent = text;
    return openModal({
      title, bodyNode: p,
      actions: [{ label: "Cancelar", value: false }, { label: okLabel, value: true, primary: true }],
    });
  }

  /* ---------- Mensagens ---------- */
  const scrollToBottom = (smooth = true) =>
    chatEl.scrollTo({ top: chatEl.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  const setHasMessages = (flag) => chatEl.classList.toggle("has-messages", flag);

  function addBubble(msg, opts = {}) {
    const el = document.createElement("div");
    el.className = `msg ${msg.role}${opts.error ? " error" : ""}${opts.instant ? " no-anim" : ""}`;
    const body = document.createElement("div");
    body.className = "msg-body";
    if (msg.role === "user") body.textContent = msg.content; // nunca interpreta HTML do usuário
    else body.innerHTML = renderMarkdown(msg.content);       // markdown já escapado
    el.appendChild(body);
    if (msg.created_at) {
      const t = document.createElement("time");
      t.className = "msg-time";
      t.textContent = fmtTime(msg.created_at);
      el.appendChild(t);
    }
    messagesEl.appendChild(el);
    setHasMessages(true);
    if (!opts.instant) scrollToBottom();
    return el;
  }

  function addTyping() {
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.setAttribute("aria-label", "O assistente está respondendo");
    el.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
    messagesEl.appendChild(el);
    setHasMessages(true);
    scrollToBottom();
    return el;
  }

  function setQuick(list) {
    quickEl.replaceChildren();
    (list || []).forEach((label) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = label;
      b.disabled = state.busy;
      b.onclick = () => sendMessage(label);
      quickEl.appendChild(b);
    });
  }

  function setBusy(value) {
    state.busy = value;
    sendBtn.disabled = value;
    $$(".chip", quickEl).forEach((c) => (c.disabled = value));
  }

  function autoGrow() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
  }

  /* ---------- Envio ---------- */
  async function sendMessage(text) {
    text = (text || "").trim();
    if (!text || state.busy) return;
    setView("chat");
    setBusy(true);
    setQuick([]);
    const userEl = addBubble({ role: "user", content: text, created_at: nowStr() });
    inputEl.value = "";
    autoGrow();
    const typing = addTyping();

    try {
      if (state.convId === null) {
        const created = await api("/api/conversations", { method: "POST" });
        state.convId = created.id;
        store.set(created.id);
      }
      const data = await api(`/api/conversations/${state.convId}/messages`, {
        method: "POST",
        body: JSON.stringify({ content: text }),
      });
      typing.remove();
      addBubble(data.assistant);
      setQuick(data.quick_replies);
      setBadge(data.ticket_count);
      refreshHistory();
    } catch (err) {
      typing.remove();
      userEl.remove();
      inputEl.value = text; // devolve o texto para o usuário tentar de novo
      autoGrow();
      addBubble({ role: "assistant", content: err.message, created_at: nowStr() }, { error: true });
      if (err.status === 503 || err.status === 502) checkStatus();
    } finally {
      setBusy(false);
      inputEl.focus();
    }
  }

  /* ---------- Conversas ---------- */
  function resetChat() {
    state.convId = null;
    messagesEl.replaceChildren();
    setHasMessages(false);
    setQuick([]);
    store.clear();
    markActive();
  }

  async function openConversation(id) {
    const data = await api(`/api/conversations/${id}`);
    state.convId = data.id;
    store.set(data.id);
    messagesEl.replaceChildren();
    data.messages.forEach((m) => addBubble(m, { instant: true }));
    setHasMessages(data.messages.length > 0);
    setQuick(data.quick_replies);
    setView("chat");
    markActive();
    scrollToBottom(false);
  }

  function newConversation() {
    resetChat();
    setView("chat");
    inputEl.focus();
    if (mobileMQ.matches) appEl.classList.remove("sb-open");
  }

  async function clearConversation() {
    if (state.convId === null || !messagesEl.children.length) { toast("Não há mensagens para limpar."); return; }
    const ok = await confirmDialog("Limpar conversa?", "As mensagens desta conversa serão apagadas. Os chamados já registrados são mantidos.", "Limpar");
    if (!ok) return;
    try {
      await api(`/api/conversations/${state.convId}/clear`, { method: "POST" });
      messagesEl.replaceChildren();
      setHasMessages(false);
      setQuick([]);
      refreshHistory();
      toast("Conversa limpa.");
    } catch (err) { toast(err.message); }
  }

  async function deleteConversation(id) {
    const ok = await confirmDialog("Excluir conversa?", "Esta conversa será removida do histórico. Os chamados registrados nela são mantidos.", "Excluir");
    if (!ok) return;
    try {
      await api(`/api/conversations/${id}`, { method: "DELETE" });
      if (state.convId === id) resetChat();
      refreshHistory();
    } catch (err) { toast(err.message); }
  }

  function markActive() {
    $$(".hist-item", historyEl).forEach((el) => el.classList.toggle("active", Number(el.dataset.id) === state.convId));
  }

  async function refreshHistory() {
    try {
      const { conversations } = await api("/api/conversations");
      historyEl.replaceChildren();
      if (!conversations.length) {
        const p = document.createElement("div");
        p.className = "hist-empty";
        p.textContent = "Nenhuma conversa ainda.";
        historyEl.appendChild(p);
        return;
      }
      conversations.forEach((c) => {
        const row = document.createElement("div");
        row.className = "hist-item";
        row.dataset.id = c.id;
        row.setAttribute("role", "listitem");
        const main = document.createElement("button");
        main.type = "button";
        main.className = "hist-main";
        main.textContent = c.title;
        main.title = c.title;
        main.onclick = () => {
          openConversation(c.id).catch((e) => toast(e.message));
          if (mobileMQ.matches) appEl.classList.remove("sb-open");
        };
        const del = document.createElement("button");
        del.type = "button";
        del.className = "hist-del";
        del.setAttribute("aria-label", "Excluir conversa");
        del.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12h10l1-12M9 7V4h6v3"/></svg>';
        del.onclick = () => deleteConversation(c.id);
        row.append(main, del);
        historyEl.appendChild(row);
      });
      markActive();
    } catch (e) { /* o histórico é opcional: ignora falhas */ }
  }

  /* ---------- Navegação ---------- */
  function setView(name) {
    state.view = name;
    Object.entries(views).forEach(([key, el]) => el.classList.toggle("hidden", key !== name));
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    $("#btn-clear").classList.toggle("hidden", name !== "chat");
    if (name === "tickets") loadTickets();
    if (name === "settings") loadSettings();
    if (mobileMQ.matches) appEl.classList.remove("sb-open");
  }

  function toggleSidebar() {
    appEl.classList.toggle(mobileMQ.matches ? "sb-open" : "sb-closed");
  }

  /* ---------- Chamados ---------- */
  function setBadge(n) {
    badgeEl.textContent = n;
    badgeEl.classList.toggle("hidden", !n);
  }

  async function loadTickets() {
    const q = $("#tickets-search").value.trim();
    const list = $("#tickets-list");
    try {
      const data = await api("/api/tickets" + (q ? "?q=" + encodeURIComponent(q) : ""));
      setBadge(data.total);
      $("#tickets-sub").textContent = data.total
        ? `${data.total} chamado${data.total > 1 ? "s" : ""} registrado${data.total > 1 ? "s" : ""}.`
        : "Consulte os chamados abertos pelo assistente.";
      list.replaceChildren();
      if (!data.tickets.length) {
        const e = document.createElement("div");
        e.className = "empty";
        e.textContent = q ? "Nenhum chamado encontrado para essa busca." : "Nenhum chamado registrado ainda. Peça ao assistente para registrar um chamado.";
        list.appendChild(e);
        return;
      }
      data.tickets.forEach((t) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "ticket";
        const top = document.createElement("div");
        top.className = "ticket-top";
        const num = document.createElement("span");
        num.className = "ticket-num";
        num.textContent = t.number;
        const pill = document.createElement("span");
        pill.className = "pill";
        pill.textContent = t.status;
        const meta = document.createElement("span");
        meta.className = "ticket-meta";
        meta.textContent = `${t.username} · ${fmtDateTime(t.opened_at)}`;
        top.append(num, pill, meta);
        const desc = document.createElement("div");
        desc.className = "ticket-desc";
        desc.textContent = t.description;
        b.append(top, desc);
        b.onclick = () => showTicket(t);
        list.appendChild(b);
      });
    } catch (err) {
      list.replaceChildren();
      const e = document.createElement("div");
      e.className = "empty";
      e.textContent = err.message;
      list.appendChild(e);
    }
  }

  function showTicket(t) {
    const wrap = document.createElement("div");
    const dl = document.createElement("dl");
    dl.className = "detail";
    [["Status", t.status], ["Usuário", t.username], ["Abertura", fmtDateTime(t.opened_at)]].forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dl.append(dt, dd);
    });
    const desc = document.createElement("div");
    desc.className = "detail-desc msg-body";
    desc.innerHTML = renderMarkdown(t.description);
    wrap.append(dl, desc);
    openModal({ title: t.number, bodyNode: wrap, wide: true, actions: [{ label: "Fechar", value: true, primary: true }] });
  }

  /* ---------- Configurações e status do Ollama ---------- */
  async function loadSettings() {
    try {
      const c = await api("/api/config");
      const rows = [
        ["Assistente", c.app], ["Modelo", c.model], ["Endpoint do Ollama", c.endpoint],
        ["Temperatura", c.temperature], ["Contexto", c.num_ctx + " tokens"],
        ["Thinking", c.thinking ? "Ativado (nunca exibido)" : "Desativado"], ["Banco de dados", c.database],
      ];
      const dl = $("#settings-list");
      dl.replaceChildren();
      rows.forEach(([k, v]) => {
        const row = document.createElement("div");
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = v;
        row.append(dt, dd);
        dl.appendChild(row);
      });
    } catch (err) { $("#settings-note").textContent = err.message; }
  }

  async function checkStatus(showResult = false) {
    let s = { online: false, model_ready: false, model: state.model };
    try { s = await api("/api/status"); } catch (e) { /* servidor local fora do ar */ }
    state.model = s.model;
    if (s.online && s.model_ready) {
      statusEl.dataset.state = "online";
      statusText.textContent = "Online";
      noticeEl.classList.add("hidden");
    } else if (s.online) {
      statusEl.dataset.state = "nomodel";
      statusText.textContent = "Modelo indisponível";
      noticeEl.innerHTML = "";
      noticeEl.append(`O modelo ${s.model} não está instalado no Ollama. Execute no terminal: `);
      const code = document.createElement("code");
      code.textContent = `ollama pull ${s.model}`;
      noticeEl.appendChild(code);
      noticeEl.classList.remove("hidden");
    } else {
      statusEl.dataset.state = "offline";
      statusText.textContent = "Offline";
      noticeEl.textContent = "Não foi possível conectar ao Ollama. Abra o aplicativo do Ollama (ou rode ollama serve) para conversar.";
      noticeEl.classList.remove("hidden");
    }
    statusEl.title = `Ollama · ${s.model}`;
    if (showResult) {
      $("#settings-note").textContent =
        statusEl.dataset.state === "online" ? "Conexão com o Ollama e modelo disponíveis."
        : statusEl.dataset.state === "nomodel" ? "O Ollama está rodando, mas o modelo não está instalado."
        : "Não foi possível conectar ao Ollama.";
    }
  }

  /* ---------- Eventos ---------- */
  sendBtn.addEventListener("click", () => sendMessage(inputEl.value));
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(inputEl.value); }
  });
  inputEl.addEventListener("input", autoGrow);

  $$(".card").forEach((c) => c.addEventListener("click", () => sendMessage(c.dataset.prompt)));
  $("#btn-new").addEventListener("click", newConversation);
  $("#btn-clear").addEventListener("click", clearConversation);
  $("#sb-toggle").addEventListener("click", toggleSidebar);
  $("#sb-backdrop").addEventListener("click", () => appEl.classList.remove("sb-open"));
  $$(".nav-item").forEach((b) => b.addEventListener("click", () => setView(state.view === b.dataset.view ? "chat" : b.dataset.view)));
  $("#btn-recheck").addEventListener("click", () => { $("#settings-note").textContent = "Verificando…"; checkStatus(true); });

  let searchTimer = null;
  $("#tickets-search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(loadTickets, 250); });

  // Botão "Copiar" dos blocos de código
  messagesEl.addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy");
    if (!btn) return;
    const code = btn.closest(".code").querySelector("code").textContent;
    try { await navigator.clipboard.writeText(code); btn.textContent = "Copiado"; }
    catch (err) { btn.textContent = "Falhou"; }
    setTimeout(() => (btn.textContent = "Copiar"), 1600);
  });

  // Ponto de entrada para autenticação futura.
  $("#profile-btn").addEventListener("click", () => { /* TODO: menu de perfil / login */ });

  /* ---------- Inicialização ---------- */
  async function init() {
    checkStatus();
    setInterval(checkStatus, 20000);
    await refreshHistory();
    api("/api/tickets").then((d) => setBadge(d.total)).catch(() => {});
    const saved = store.get();
    if (saved) { try { await openConversation(Number(saved)); } catch (e) { resetChat(); } }
    inputEl.focus();
  }
  init();
})();
"""

# ======================================================================
# 10. INICIALIZAÇÃO DA APLICAÇÃO
# ======================================================================
if __name__ == "__main__":
    init_db()
    print(f"{APP_NAME} disponível em http://{HOST}:{PORT}")
    print(f"Modelo: {MODEL} | Ollama: {OLLAMA_BASE}")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
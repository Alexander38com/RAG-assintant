import os
import re
import time
import shutil
import json
import secrets
import hashlib
import fitz  # PyMuPDF
import streamlit as st
from llama_index.core import (
    VectorStoreIndex,
    Document,
    StorageContext,
    Settings,
    PromptTemplate
)
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# - - - Попытка мониторинга VRAM - - -
try:
    import pynvml
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    has_pynvml = True
except Exception:
    has_pynvml = False

def get_vram_status():
    if has_pynvml:
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
            return f"{mem.used / (1024**3):.2f} / {mem.total / (1024**3):.2f} ГБ"
        except Exception:
            return "Отказ датчика"
    return "Доступно (RTX 5060)"

# - - - Конфигурация страницы - - -
st.set_page_config(page_title="RAG-Ассистент Аналитика", page_icon="🔒", layout="wide")

BASE_DATA_DIR = "./user_data"
AUTH_FILE = os.path.join(BASE_DATA_DIR, "users_auth.json")
ADMIN_USERS = ["protasov", "admin"]  # Список логинов с правами администратора
os.makedirs(BASE_DATA_DIR, exist_ok=True)

# - - - Криптографическое хеширование (PBKDF2-HMAC-SHA256 + Соль) - - -
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        bytes.fromhex(salt),
        100000
    ).hex()
    return f"{salt}${pwd_hash}"

def verify_password(stored_entry: str, provided_password: str) -> bool:
    try:
        salt, expected_hash = stored_entry.split('$')
        computed_hash = hashlib.pbkdf2_hmac(
            'sha256',
            provided_password.encode('utf-8'),
            bytes.fromhex(salt),
            100000
        ).hex()
        return secrets.compare_digest(computed_hash, expected_hash)
    except Exception:
        return False

def load_user_db() -> dict:
    if not os.path.exists(AUTH_FILE):
        default_users = {
            "protasov": hash_password("admin123")
        }
        with open(AUTH_FILE, "w", encoding="utf-8") as f:
            json.dump(default_users, f, indent=2)
        return default_users
    try:
        with open(AUTH_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_user_db(user_db: dict):
    with open(AUTH_FILE, "w", encoding="utf-8") as f:
        json.dump(user_db, f, indent=2)

USER_DB = load_user_db()

# - - - Очистка текста от артефактов - - -
def clean_llm_text(text: str) -> str:
    cleaned = re.sub(r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]', '', text)
    return cleaned.strip()

# - - - Экран авторизации и регистрации - - -
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.logged_in_user = None
    st.session_state.active_workspace_user = None

def render_auth():
    st.title("🔒 Корпоративный RAG-ассистент")
    st.caption("Локальная система бизнес-аналитики с разделением доступа и режимом аудита (RTX 5060)")
    
    col_main, _ = st.columns([1.2, 1.8])
    with col_main:
        tab_login, tab_reg = st.tabs(["Вход в систему", "Регистрация нового аналитика"])
        
        with tab_login:
            st.subheader("Авторизация")
            login_user = st.text_input("Логин:", key="login_u").strip().lower()
            login_pass = st.text_input("Пароль:", type="password", key="login_p")
            
            if st.button("Войти в аккаунт", type="primary", use_container_width=True):
                if login_user in USER_DB and verify_password(USER_DB[login_user], login_pass):
                    st.session_state.authenticated = True
                    st.session_state.logged_in_user = login_user
                    st.session_state.active_workspace_user = login_user
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль")
        
        with tab_reg:
            st.subheader("Создание аккаунта")
            reg_user = st.text_input("Придумайте логин (латиница, цифры):", key="reg_u").strip().lower()
            reg_pass1 = st.text_input("Придумайте пароль:", type="password", key="reg_p1")
            reg_pass2 = st.text_input("Повторите пароль:", type="password", key="reg_p2")
            
            if st.button("Зарегистрироваться", use_container_width=True):
                if not reg_user or not reg_pass1:
                    st.warning("Логин и пароль не могут быть пустыми!")
                elif not re.match(r'^[a-zA-Z0-9_\-\.]+$', reg_user):
                    st.error("Логин может содержать только латинские буквы, цифры и знаки _ - .")
                elif reg_user in USER_DB:
                    st.error("Пользователь с таким логином уже существует!")
                elif reg_pass1 != reg_pass2:
                    st.error("Введенные пароли не совпадают!")
                elif len(reg_pass1) < 4:
                    st.warning("Пароль должен содержать не менее 4 символов!")
                else:
                    USER_DB[reg_user] = hash_password(reg_pass1)
                    save_user_db(USER_DB)
                    new_u_dir = os.path.join(BASE_DATA_DIR, reg_user)
                    os.makedirs(os.path.join(new_u_dir, "docs"), exist_ok=True)
                    os.makedirs(os.path.join(new_u_dir, "qdrant_db"), exist_ok=True)
                    st.success(f"Аккаунт '{reg_user}' создан! Авторизуйтесь на соседней вкладке.")

if not st.session_state.authenticated:
    render_auth()
    st.stop()

# - - - Определение активного рабочего пространства (Admin Impersonation / View) - - -
LOGGED_USER = st.session_state.logged_in_user
IS_ADMIN = LOGGED_USER in ADMIN_USERS

# Администратор может переключаться между пользователями
if IS_ADMIN:
    st.sidebar.markdown("### 👑 Панель администратора")
    all_users = sorted(list(USER_DB.keys()))
    current_selected = st.session_state.active_workspace_user if st.session_state.active_workspace_user in all_users else LOGGED_USER
    selected_user = st.sidebar.selectbox(
        "Просмотр пространства аналитика:",
        all_users,
        index=all_users.index(current_selected)
    )
    if selected_user != st.session_state.active_workspace_user:
        st.session_state.active_workspace_user = selected_user
        st.session_state.messages = []
        st.rerun()
else:
    st.session_state.active_workspace_user = LOGGED_USER

VIEW_USER = st.session_state.active_workspace_user

# Пути к изолированным данным выбранного пользователя
USER_DIR = os.path.join(BASE_DATA_DIR, VIEW_USER)
DOCS_DIR = os.path.join(USER_DIR, "docs")
DB_DIR = os.path.join(USER_DIR, "qdrant_db")
HISTORY_FILE = os.path.join(USER_DIR, "chat_history.json")

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)
COLLECTION_NAME = f"kb_{VIEW_USER}"

# - - - История сообщений выбранного пользователя - - -
def load_chat_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_chat_history(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

if "messages" not in st.session_state or not st.session_state.messages:
    st.session_state.messages = load_chat_history()

# - - - Модели Ollama - - -
@st.cache_resource
def init_models():
    embed_model = OllamaEmbedding(
        model_name="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    llm = Ollama(
        model="qwen2.5:7b-instruct-q4_K_M",
        base_url="http://localhost:11434",
        temperature=0.1,
        context_window=4096,
        request_timeout=120.0
    )
    Settings.embed_model = embed_model
    Settings.llm = llm
    return embed_model, llm

embed_model, llm = init_models()

@st.cache_resource
def get_cached_qdrant_client(db_path: str):
    """Синглтон Qdrant-клиента для предотвращения повторной блокировки файла flock."""
    return QdrantClient(path=db_path)

def get_user_vector_store(db_path: str, collection_name: str):
    client = get_cached_qdrant_client(db_path)
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    return client, vector_store

qdrant_client, vector_store = get_user_vector_store(DB_DIR, COLLECTION_NAME)

QA_PROMPT = PromptTemplate(
    "Ты — профессиональный ассистент корпоративного бизнес-аналитика.\\n"    "Сформируй четкий и фактологически точный ответ на вопрос пользователя, "    "опираясь ИСКЛЮЧИТЕЛЬНО на предоставленный ниже контекст документов.\\n"    "Если в контексте нет однозначного ответа, прямо напиши: 'В предоставленных документах информация отсутствует'.\\n"    "Каждый факт подтверждай ссылкой на документ, пункт и страницу.\\n"    "Отвечай исключительно на чистом русском языке без сторонних символов.\\n\\n"    "КОНТЕКСТ ДОКУМЕНТОВ:\\n"    "- - - - - - - - - - - - - - - - - - - - -\\n"    "{context_str}\\n"    "- - - - - - - - - - - - - - - - - - - - -\\n"    "ВОПРОС: {query_str}\\n"    "АНАЛИТИЧЕСКИЙ ОТВЕТ:\\n")

def load_single_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""
    file_name = os.path.basename(file_path)
    
    if ext == ".pdf":
        doc = fitz.open(file_path)
        for page_idx, page in enumerate(doc, start=1):
            page_text = page.get_text("text")
            if page_text.strip():
                text += f"\\n- - - [Документ: {file_name}, Стр. {page_idx}] - - -\\n" + page_text
        doc.close()
    elif ext == ".docx":
        import docx2txt
        text = docx2txt.process(file_path)
    elif ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().replace('\\r\\n', '\\n').replace('\\xa0', ' ')
    elif ext == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(file_path, data_only=True)
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            text += f"\\n- - - [Лист: {sheet}] - - -\\n"
            for row in ws.iter_rows(values_only=True):
                row_str = " | ".join([str(val) for val in row if val is not None])
                if row_str.strip():
                    text += row_str + "\\n"
    
    if not text.strip():
        return None
    return Document(text=text, metadata={"file_name": file_name})

# - - - Верхняя панель статуса - - -
if IS_ADMIN and VIEW_USER != LOGGED_USER:
    st.warning(f"⚠️ Вы находитесь в режиме администратора (просмотр аккаунта `{VIEW_USER}`). Все действия отображаются от имени этого пользователя.")

st.title(f"📊 Рабочее пространство: `{VIEW_USER}`")
st.caption("Локальный RAG On-Premise: изолированные документы, векторный поиск и история сессий (RTX 5060)")

# - - - Боковая панель - - -
with st.sidebar:
    st.write(f"Текущий вход: **{LOGGED_USER}** {'(Администратор)' if IS_ADMIN else ''}")
    if st.button("Выйти из аккаунта", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.logged_in_user = None
        st.session_state.active_workspace_user = None
        st.session_state.messages = []
        st.rerun()

    st.markdown("- - -")
    st.header(f"📁 База знаний: {VIEW_USER}")
    uploaded_files = st.file_uploader(
        "Загрузить документы (PDF, DOCX, XLSX, TXT):", 
        accept_multiple_files=True,
        type=["pdf", "docx", "xlsx", "txt"]
    )
    
    col1, col2 = st.columns(2)
    with col1:
        start_index = st.button("Индексировать", type="primary", use_container_width=True)
    with col2:
        clear_db = st.button("Сброс базы", use_container_width=True)
        
    if clear_db:
        # 1. Удаление коллекции из Qdrant через официальный метод СУБД (без трогания открытых файлов на диске)
        try:
            if qdrant_client.collection_exists(COLLECTION_NAME):
                qdrant_client.delete_collection(COLLECTION_NAME)
        except Exception as e:
            st.error(f"Ошибка при очистке векторной базы: {e}")

        # 2. Очистка загруженных документов пользователя на диске
        if os.path.exists(DOCS_DIR):
            for fname in os.listdir(DOCS_DIR):
                fpath = os.path.join(DOCS_DIR, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                    except Exception:
                        pass

        # 3. Сброс состояния в Streamlit
        st.session_state.pop("rag_index", None)
        st.success(f"База знаний и документы пользователя `{VIEW_USER}` успешно сброшены!")
        time.sleep(0.5)
        st.rerun()

    if start_index:
        saved_files = []
        if uploaded_files:
            for uf in uploaded_files:
                target_path = os.path.join(DOCS_DIR, uf.name)
                with open(target_path, "wb") as f:
                    f.write(uf.getbuffer())
                saved_files.append(target_path)
        else:
            saved_files = [os.path.join(DOCS_DIR, f) for f in os.listdir(DOCS_DIR) if os.path.isfile(os.path.join(DOCS_DIR, f))]

        if not saved_files:
            st.warning("Пожалуйста, загрузите хотя бы один файл!")
        else:
            with st.spinner("Парсинг и индексация документов..."):
                documents = []
                for fp in saved_files:
                    doc = load_single_document(fp)
                    if doc:
                        documents.append(doc)
                
                if not documents:
                    st.error("Не удалось извлечь печатный текст!")
                else:
                    node_parser = SentenceWindowNodeParser.from_defaults(
                        window_size=3,
                        window_metadata_key="window",
                        original_text_metadata_key="original_text"
                    )
                    nodes = node_parser.get_nodes_from_documents(documents)
                    
                    storage_context = StorageContext.from_defaults(vector_store=vector_store)
                    index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)
                    
                    st.session_state["rag_index"] = index
                    st.success(f"Готово! Загружено файлов: {len(documents)}, создано узлов: {len(nodes)}")

    if os.path.exists(DOCS_DIR):
        current_docs = [f for f in os.listdir(DOCS_DIR) if os.path.isfile(os.path.join(DOCS_DIR, f))]
        if current_docs:
            st.markdown("- - -")
            st.markdown(f"**Документы в базе ({len(current_docs)}):**")
            for cd in current_docs:
                st.caption(f"📄 {cd}")

    st.markdown("- - -")
    if st.button("Очистить историю сообщений", use_container_width=True):
        st.session_state.messages = []
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.rerun()

# - - - Вывод истории сообщений - - -
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# - - - Диалог - - -
if prompt := st.chat_input(f"Задайте вопрос по документам `{VIEW_USER}`..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_chat_history(st.session_state.messages)
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
            retriever = index.as_retriever(similarity_top_k=8)
            
            t_retrieval_start = time.perf_counter()
            with st.spinner("1/2: Поиск фрагментов в базе Qdrant..."):
                source_nodes = retriever.retrieve(prompt)
            t_retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000

            postprocessor = MetadataReplacementPostProcessor(target_metadata_key="window")
            processed_nodes = postprocessor.postprocess_nodes(source_nodes)

            context_str = "\\n\\n".join([n.node.get_content() for n in processed_nodes])
            full_prompt = QA_PROMPT.format(context_str=context_str, query_str=prompt)

            t_gen_start = time.perf_counter()
            with st.spinner("2/2: Генерация ответа на GPU RTX 5060..."):
                response = llm.complete(full_prompt)
            t_gen_s = time.perf_counter() - t_gen_start
            
            cleaned_answer = clean_llm_text(response.text)
            approx_tokens = len(cleaned_answer) / 3.2
            tok_per_sec = approx_tokens / t_gen_s if t_gen_s > 0 else 0

            st.markdown(cleaned_answer)

            st.session_state.messages.append({"role": "assistant", "content": cleaned_answer})
            save_chat_history(st.session_state.messages)

            st.markdown("- - -")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Поиск (Qdrant)", f"{t_retrieval_ms:.1f} мс")
            m2.metric("Генерация (LLM)", f"{t_gen_s:.2f} с")
            m3.metric("Скорость вывода", f"{tok_per_sec:.1f} ток/с")
            m4.metric("VRAM RTX 5060", get_vram_status())

            with st.expander("🔍 Нативный аудит: полный промпт и найденный контекст"):
                st.markdown("**Что физически передано на вход Qwen 2.5:**")
                st.code(full_prompt, language="markdown")
                
                st.markdown("**Найденные фрагменты из базы знаний:**")
                for i, node in enumerate(source_nodes, 1):
                    fn = node.node.metadata.get("file_name", "Файл")
                    st.markdown(f"**[{i}] Документ: `{fn}` | Score: `{node.score:.4f}`**")
                    st.caption(node.node.get_content())

        except Exception as e:
            st.error(f"Сначала загрузите и проиндексируйте документы через панель слева! Ошибка: {e}")

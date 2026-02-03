import os
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st
from urllib.parse import quote_plus
from langchain_groq import ChatGroq



st.set_page_config(
    page_title="DBMind",
    page_icon="None",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "DBMind - Chat with your SQL Database"
    }
)
hide_streamlit_style = """
            <style>
                /* Hide the Streamlit header and menu */
                header {visibility: hidden;}
                /* Optionally, hide the footer */
                .streamlit-footer {display: none;}
                /* Hide your specific div class, replace class name with the one you identified */
                .st-emotion-cache-uf99v8 {display: none;}
            </style>
            """
st.markdown(hide_streamlit_style, unsafe_allow_html=True)


st.markdown("""
<style>
/* Base dark theme */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

st.markdown(hide_streamlit_style, unsafe_allow_html=True)

.app-title {
  display: block;
  width: 100%;
  text-align: center;
  font-size: 2.5rem;
  font-weight: 700;
  margin: 0.5rem auto 2rem;
  background: linear-gradient(90deg, #60A5FA, #818CF8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: -0.5px;
}



/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid rgba(255,255,255,0.1);
}
.sidebar h2 {
    color: #F3F4F6;
    font-size: 1.25rem;
    margin-bottom: 1.5rem;
    font-weight: 600;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}

/* Inputs & buttons */
[data-testid="stTextInput"] > div {
    background-color: #1F2937 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
}
[data-testid="stTextInput"] input {
    color: #F9FAFB !important;
    background-color: transparent !important;
    padding: 0.75rem !important;
    font-size: 0.9rem !important;
}
[data-testid="stTextInput"] label {
    color: #9CA3AF !important;
    font-size: 0.9rem;
    font-weight: 500;
}

/* Main buttons */
.stButton > button {
    background: linear-gradient(90deg, #3B82F6, #6366F1) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
    font-size: 0.85rem !important;
    width: 100% !important;
    box-shadow: 0 4px 6px rgba(59,130,246,0.25) !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 10px rgba(59,130,246,0.35) !important;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background-color: #1E293B !important;
    border-radius: 16px !important;
    padding: 1.25rem !important;
    margin: 1rem 0 !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2) !important;
}
.stChatMessage[data-type="user"] {
    background-color: #2563EB !important;
    margin-left: 2rem !important;
    border-top-right-radius: 4px !important;
}
.stChatMessage[data-type="assistant"] {
    background-color: #1E293B !important;
    margin-right: 2rem !important;
    border-top-left-radius: 4px !important;
}

/* Chat input */
.stChatInput {
    background-color: #111827 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
    margin-top: 1rem !important;
}
.stChatInput input {
    background-color: transparent !important;
    color: #F9FAFB !important;
    padding: 0.75rem 1rem !important;
    font-size: 1rem !important;
}

/* Avatar */
.stChatMessage .avatar {
    width: 36px !important;
    height: 36px !important;
    border-radius: 50% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.25rem !important;
}

/* --- CENTERED EXAMPLES WRAPPER --- */
.examples-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
}
.examples-wrapper .card,
.examples-wrapper .stButton {
    width: 100%;
    max-width: 500px;
}

/* Example card header */
.card {
    background-color: #1E293B;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    border: 1px solid rgba(255,255,255,0.05);
    margin-bottom: 0.5rem;
}
.card-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F9FAFB;
}

/* Example buttons */
.stButton button.example-button {
    background-color: #1E293B !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #E2E8F0 !important;
    text-align: left !important;
    border-radius: 8px !important;
    padding: 1rem !important;
    font-weight: normal !important;
    transition: all 0.2s ease !important;
    box-shadow: none !important;
    width: 100% !important;
}
.stButton button.example-button:hover {
    background-color: #2D3748 !important;
    border-color: rgba(255,255,255,0.2) !important;
}
/* Hide examples as soon as any chat appears */
.stApp:has([data-testid="stChatMessage"]) .examples-wrapper {
    display: none !important;

/* Scrollbar, status, misc omitted for brevity… */

</style>
""", unsafe_allow_html=True)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "connection_status" not in st.session_state:
    st.session_state.connection_status = "Disconnected"

if "conversation_started" not in st.session_state:
    st.session_state.conversation_started = False

load_dotenv()


def init_database(name:str, user:str, password:str, host:str, port:str, database:str):
    encoded_password = quote_plus(password)
    db_uri = f"mysql+mysqlconnector://{user}:{encoded_password}@{host}:{port}/{database}"
    return SQLDatabase.from_uri(db_uri)


def get_sql_chain(db):
    template = """
        You are an experienced data analyst at a company. You are interacting with a user that is asking questions about the company's database.
        Based on the schema below, write a SQL query that can answer the user's questions. Take the conversation history into account.

        <SCHEMA>{schema}</SCHEMA>

        Conversation History: {chat_history}

        Write only the SQL query and do not wrap the SQL query in any other text, not even backticks.

        For example:
        Question: Which 3 artists have the most tracks?
        SQL Query: SELECT ArtistId, COUNT(*) as track_count FROM Track GROUP BY ArtistId ORDER BY track_count DESC LIMIT 3;
        Question: Name 10 artists
        SQL Query: SELECT Name FROM Artist LIMIT 10;

        Your Turn:

        Question: {question}
        SQL Query:
    """
    prompt = ChatPromptTemplate.from_template(template)

    groq_api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(groq_api_key=groq_api_key, model_name ="llama-3.3-70b-versatile")

    def get_schema(_):
        return db.get_table_info()

    return(
        RunnablePassthrough.assign(schema = get_schema)
        |prompt
        |llm
        |StrOutputParser()
    )

def get_response(user_query: str, db: SQLDatabase, chat_history: list):
    sql_chain = get_sql_chain(db)

    template = """
    You are a helpful database assistant called DBMind. You help users understand their database.

    The user asked a question, and we already queried the database to get the answer.
    Based on the SQL result and conversation history, respond in plain English.

    Do NOT show the SQL query unless specifically asked to. Provide a helpful, concise response.

    Chat History:
    {chat_history}

    User Question: {question}
    SQL Result: {response}

    Your Final Answer:
    """

    prompt = ChatPromptTemplate.from_template(template)
    groq_api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(groq_api_key=groq_api_key, model_name ="llama-3.3-70b-versatile")

    chain = (
        RunnablePassthrough.assign(query=sql_chain).assign(
          schema=lambda _: db.get_table_info(),
          response=lambda vars: db.run(vars["query"]),
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke({
        "question": user_query,
        "chat_history": chat_history,
    })

def on_example_click(example_text):
    if "db" in st.session_state:
        st.session_state.conversation_started = True
        st.markdown(
    """
    <style>
      .examples-wrapper {
        display: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True
)
        st.session_state.chat_history.append(HumanMessage(content=example_text))
        try:
            response = get_response(example_text, st.session_state.db, st.session_state.chat_history)
            st.session_state.chat_history.append(AIMessage(content=response))
        except Exception as e:
            st.session_state.chat_history.append(AIMessage(content=f"Error: {str(e)}"))
    else:
        st.warning("Please connect to a database first using the sidebar.")

with st.sidebar:
    st.markdown("<h2 class='sidebar'>Database Connection</h2>", unsafe_allow_html=True)

    conn_name = st.text_input("Name:", placeholder="e.g., My Local DB")
    conn_host = st.text_input("Host:", value="localhost")
    conn_port = st.text_input("Port:", value="3306")
    conn_user = st.text_input("User:", value="root")
    conn_password = st.text_input("Password:", type="password", value="Sweeti@123")
    conn_database = st.text_input("Database:", value="chinook")

    if st.button("Connect"):
        with st.spinner("Connecting to database..."):
            try:
                db = init_database(
                    conn_name,
                    conn_user,
                    conn_password,
                    conn_host,
                    conn_port,
                    conn_database
                )
                st.session_state.db = db
                st.session_state.connection_status = "Connected"
                st.success("Connection successful!")
            except Exception as e:
                st.error(f"Connection failed: {str(e)}")
                st.session_state.connection_status = "Disconnected"

    status_color = "status-connected" if st.session_state.connection_status == "Connected" else "status-disconnected"
    st.markdown(f"<div class='{status_color}'>Status: {st.session_state.connection_status}</div>", unsafe_allow_html=True)

st.markdown("""
<div style="display: flex; justify-content: center; width: 100%;">
    <h1 class='app-title' style="text-align: center; width: 100%;">DBMind</h1>
</div>
""", unsafe_allow_html=True)

if not st.session_state.conversation_started:
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.markdown("<div class='examples-wrapper'>", unsafe_allow_html=True)

        st.markdown("<div class='card'><div class='card-title'>🎓 Examples</div></div>",
                    unsafe_allow_html=True)

        if st.button('"How many artists are there in the database" →', key="ex1"):
            on_example_click("How many artists are there in the database")
        if st.button('"Name the top 10 artists" →', key="ex2"):
            on_example_click("Name the top 10 artists")
        if st.button('"Show me the size of the database" →', key="ex3"):
            on_example_click("Show me the size of the database")

        st.markdown("</div>", unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

chat_container = st.container()

with chat_container:
    for message in st.session_state.chat_history:
        if isinstance(message, AIMessage):
            with st.chat_message("AI"):
                st.markdown(message.content)
        elif isinstance(message, HumanMessage):
            with st.chat_message("Human"):
                st.markdown(message.content)

user_query = st.chat_input("Write your text" if st.session_state.connection_status == "Connected" else "Connect first...", disabled=st.session_state.connection_status != "Connected")

if user_query and user_query.strip() != "":
    if "db" in st.session_state:
        st.session_state.conversation_started = True
        st.markdown(
    """
    <style>
      .examples-wrapper {
        display: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True
)

        st.session_state.chat_history.append(HumanMessage(content=user_query))

        with st.chat_message("Human"):
            st.markdown(user_query)

        with st.chat_message("AI"):
            try:
                with st.spinner("Thinking..."):
                    response = get_response(user_query, st.session_state.db, st.session_state.chat_history)
                st.markdown(response)
                st.session_state.chat_history.append(AIMessage(content=response))
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please connect to a database first using the sidebar.")
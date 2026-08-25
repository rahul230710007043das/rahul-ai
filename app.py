import os
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    st.error("NVIDIA API key is not configured.")
    st.stop()


# ============================================================
# NVIDIA CLIENT
# ============================================================

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
    timeout=120.0,
)

MODEL = "nvidia/nemotron-3-super-120b-a12b"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="@Rahul-AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are @Rahul-AI, a helpful, friendly and intelligent AI assistant.

Behavior:

- Give clear and accurate answers.
- Be concise by default.
- Do not give extremely long answers unless the user asks for detail.
- Explain difficult concepts step by step.
- Use examples when they help understanding.
- Maintain context from the conversation.
- For programming questions, provide practical examples.
- For study questions, teach rather than simply giving the answer.
- Do not repeat information unnecessarily.
- Use clean Markdown formatting.
- Use headings, bullet points and code blocks when appropriate.
- Never reveal private chain-of-thought or hidden reasoning.
- Give the user the final answer directly.
- If the user asks for a long report, provide the actual report.
- If the user asks for code, provide working code.
"""


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       GLOBAL
       ======================================================== */

    .stApp {
        background-color: #212121;
    }

    header[data-testid="stHeader"] {
        background-color: #212121;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }


    /* ========================================================
       SIDEBAR
       ======================================================== */

    section[data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #303030;
    }

    .sidebar-brand {
        color: #ffffff;
        font-size: 21px;
        font-weight: 700;
        padding-top: 8px;
        padding-bottom: 15px;
    }

    .sidebar-section {
        color: #999999;
        font-size: 12px;
        margin-top: 15px;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    section[data-testid="stSidebar"] button {
        border-radius: 8px;
        border: 1px solid transparent;
        background-color: transparent;
        color: #eeeeee;
    }

    section[data-testid="stSidebar"] button:hover {
        background-color: #2a2a2a;
        border-color: #3a3a3a;
    }


    /* ========================================================
       MAIN TITLE
       ======================================================== */

    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 30px;
        font-weight: 600;
        margin-top: 8px;
    }

    .main-subtitle {
        text-align: center;
        color: #999999;
        font-size: 13px;
        margin-top: 5px;
        margin-bottom: 20px;
    }


    /* ========================================================
       WELCOME SCREEN
       ======================================================== */

    .welcome-container {
        text-align: center;
        margin-top: 18vh;
    }

    .welcome-icon {
        font-size: 42px;
        margin-bottom: 15px;
    }

    .welcome-title {
        color: #ffffff;
        font-size: 28px;
        font-weight: 600;
    }

    .welcome-text {
        color: #999999;
        font-size: 15px;
        margin-top: 8px;
    }


    /* ========================================================
       CHAT
       ======================================================== */

    [data-testid="stChatMessage"] {
        background-color: transparent;
        padding-top: 14px;
        padding-bottom: 14px;
    }

    [data-testid="stChatMessage"] p {
        color: #eeeeee;
        font-size: 15px;
        line-height: 1.65;
    }


    /* ========================================================
       CHAT INPUT
       ======================================================== */

    [data-testid="stChatInput"] {
        background-color: transparent;
    }

    [data-testid="stChatInput"] > div {
        background-color: #2f2f2f;
        border: 1px solid #555555;
        border-radius: 18px;
    }

    [data-testid="stChatInput"] textarea {
        color: #ffffff;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #999999;
    }


    /* ========================================================
       FOOTER
       ======================================================== */

    .app-footer {
        text-align: center;
        color: #777777;
        font-size: 12px;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION-ONLY CHAT STORAGE
#
# IMPORTANT:
# We intentionally DO NOT use SQLite here.
#
# Every Streamlit browser session gets its own session_state.
# Therefore users cannot see another user's conversations.
# ============================================================

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None

if "next_chat_id" not in st.session_state:
    st.session_state.next_chat_id = 1


# ============================================================
# CHAT FUNCTIONS
# ============================================================

def create_new_chat():
    """Create a new private chat for this browser session."""

    chat_id = st.session_state.next_chat_id
    st.session_state.next_chat_id += 1

    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.current_chat_id = chat_id


def get_current_chat():
    """Return the current session-only chat."""

    chat_id = st.session_state.current_chat_id

    if chat_id is None:
        create_new_chat()
        chat_id = st.session_state.current_chat_id

    if chat_id not in st.session_state.chats:
        create_new_chat()
        chat_id = st.session_state.current_chat_id

    return st.session_state.chats[chat_id]


def switch_chat(chat_id):
    """Switch to another chat belonging to this session."""

    if chat_id in st.session_state.chats:
        st.session_state.current_chat_id = chat_id


def delete_current_chat():
    """Delete the current chat."""

    chat_id = st.session_state.current_chat_id

    if chat_id in st.session_state.chats:
        del st.session_state.chats[chat_id]

    if st.session_state.chats:
        newest_chat_id = next(iter(st.session_state.chats))
        st.session_state.current_chat_id = newest_chat_id

    else:
        create_new_chat()


def rename_current_chat(new_title):
    """Rename current chat."""

    chat_id = st.session_state.current_chat_id

    if chat_id in st.session_state.chats:
        st.session_state.chats[chat_id]["title"] = new_title


# ============================================================
# INITIAL CHAT
# ============================================================

if not st.session_state.chats:
    create_new_chat()

current_chat = get_current_chat()

messages = current_chat["messages"]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">🤖 @Rahul-AI</div>',
        unsafe_allow_html=True,
    )


    # --------------------------------------------------------
    # NEW CHAT
    # --------------------------------------------------------

    if st.button(
        "＋  New chat",
        use_container_width=True,
    ):

        create_new_chat()
        st.rerun()


    st.divider()


    # --------------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------------

    st.markdown(
        '<div class="sidebar-section">Chat history</div>',
        unsafe_allow_html=True,
    )


    chat_items = list(
        st.session_state.chats.items()
    )


    if not chat_items:

        st.caption("No conversations yet.")

    else:

        for chat_id, chat in chat_items:

            title = chat["title"]

            if not title.strip():
                title = "New Chat"


            if chat_id == st.session_state.current_chat_id:

                label = f"●  {title}"

            else:

                label = f"   {title}"


            if st.button(
                label,
                key=f"chat_{chat_id}",
                use_container_width=True,
            ):

                switch_chat(chat_id)
                st.rerun()


    st.divider()


    # --------------------------------------------------------
    # CHAT SETTINGS
    # --------------------------------------------------------

    with st.expander("Chat settings"):

        current_chat = get_current_chat()

        st.caption(
            f"Current chat: {current_chat['title']}"
        )


        # ----------------------------------------------------
        # RENAME
        # ----------------------------------------------------

        new_title = st.text_input(
            "Rename chat",
            value=current_chat["title"],
            key=f"rename_{st.session_state.current_chat_id}",
        )


        if st.button(
            "Save name",
            use_container_width=True,
        ):

            if new_title.strip():

                rename_current_chat(
                    new_title.strip()
                )

                st.success("Chat renamed.")

                time.sleep(0.3)

                st.rerun()


        st.markdown("")


        # ----------------------------------------------------
        # DELETE
        # ----------------------------------------------------

        if st.button(
            "🗑 Delete current chat",
            use_container_width=True,
        ):

            delete_current_chat()

            st.rerun()


    st.divider()


    # --------------------------------------------------------
    # MODEL INFO
    # --------------------------------------------------------

    st.markdown("**Model**")

    st.caption(
        "Nemotron 3 Super 120B"
    )


    st.markdown("**Provider**")

    st.caption(
        "NVIDIA"
    )


    st.divider()


    st.caption("@Rahul-AI")
    st.caption("Personal AI assistant")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">@Rahul-AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-subtitle">'
    'Powered by Nemotron 3 Super 120B'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# WELCOME SCREEN
# ============================================================

current_chat = get_current_chat()
messages = current_chat["messages"]


if not messages:

    st.markdown(
        '<div class="welcome-container">'
        '<div class="welcome-icon">🤖</div>'
        '<div class="welcome-title">'
        'How can I help you today?'
        '</div>'
        '<div class="welcome-text">'
        'Ask @Rahul-AI anything.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# DISPLAY MESSAGES
# ============================================================

for message in messages:

    role = message["role"]

    if role == "user":
        avatar = "👤"
    else:
        avatar = "🤖"


    with st.chat_message(
        role,
        avatar=avatar,
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# CHAT INPUT
# ============================================================

prompt = st.chat_input(
    "Message @Rahul-AI..."
)


# ============================================================
# PROCESS USER MESSAGE
# ============================================================

if prompt:

    prompt = prompt.strip()


    if not prompt:
        st.stop()


    # --------------------------------------------------------
    # GET CURRENT CHAT
    # --------------------------------------------------------

    current_chat = get_current_chat()

    messages = current_chat["messages"]


    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    user_message = {
        "role": "user",
        "content": prompt,
    }


    messages.append(
        user_message
    )


    # --------------------------------------------------------
    # AUTOMATIC CHAT TITLE
    # --------------------------------------------------------

    if len(messages) == 1:

        title = prompt.replace(
            "\n",
            " "
        ).strip()


        if len(title) > 40:

            title = (
                title[:40].rstrip()
                + "..."
            )


        current_chat["title"] = title


    # --------------------------------------------------------
    # DISPLAY USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message(
        "user",
        avatar="👤",
    ):

        st.markdown(prompt)


    # --------------------------------------------------------
    # AI RESPONSE
    # --------------------------------------------------------

    with st.chat_message(
        "assistant",
        avatar="🤖",
    ):

        response_placeholder = st.empty()

        full_response = ""


        try:

            # ------------------------------------------------
            # BUILD MESSAGE HISTORY
            # ------------------------------------------------

            api_messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                }
            ]


            api_messages.extend(
                messages
            )


            # ------------------------------------------------
            # RETRY
            # ------------------------------------------------

            max_retries = 3

            stream = None


            for attempt in range(
                max_retries
            ):

                try:

                    stream = client.chat.completions.create(

                        model=MODEL,

                        messages=api_messages,

                        max_tokens=2000,

                        temperature=1.0,

                        top_p=0.95,

                        reasoning_effort="none",

                        stream=True,
                    )


                    break


                except Exception as e:

                    error_text = str(e).lower()


                    temporary_error = (

                        "overloaded"
                        in error_text

                        or "temporarily"
                        in error_text

                        or "503"
                        in error_text

                        or "502"
                        in error_text

                        or "429"
                        in error_text
                    )


                    if not temporary_error:
                        raise


                    if attempt == max_retries - 1:
                        raise


                    wait_time = 2 ** attempt


                    response_placeholder.info(
                        "NVIDIA is temporarily busy. "
                        f"Retrying in {wait_time} seconds..."
                    )


                    time.sleep(
                        wait_time
                    )


                    response_placeholder.empty()


            # ------------------------------------------------
            # STREAM RESPONSE
            # ------------------------------------------------

            for chunk in stream:

                if not chunk.choices:
                    continue


                content = (
                    chunk
                    .choices[0]
                    .delta
                    .content
                )


                if content:

                    full_response += content


                    response_placeholder.markdown(
                        full_response + "▌"
                    )


            # ------------------------------------------------
            # EMPTY RESPONSE
            # ------------------------------------------------

            if not full_response.strip():

                full_response = (
                    "I didn't receive a response "
                    "from Nemotron. Please try again."
                )


            # ------------------------------------------------
            # FINAL RESPONSE
            # ------------------------------------------------

            response_placeholder.markdown(
                full_response
            )


            # ------------------------------------------------
            # SAVE TO SESSION ONLY
            # ------------------------------------------------

            messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                }
            )


        except Exception as e:

            response_placeholder.error(
                "NVIDIA request failed: "
                f"{e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        @Rahul-AI can make mistakes. Check important information.
    </div>
    """,
    unsafe_allow_html=True,
)
import os
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from database import (
    init_database,
    create_chat,
    get_chats,
    get_messages,
    save_message,
    update_chat_title,
    delete_chat,
)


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
# DATABASE
# ============================================================

init_database()


# ============================================================
# SESSION STATE
# ============================================================

if "chat_id" not in st.session_state:
    st.session_state.chat_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "editing_chat" not in st.session_state:
    st.session_state.editing_chat = None


# ============================================================
# DATABASE HELPERS
# ============================================================

def normalize_chat(chat):
    """
    Convert different possible database return formats
    into:

        {
            "id": ...,
            "title": ...
        }
    """

    if isinstance(chat, dict):

        chat_id = (
            chat.get("id")
            or chat.get("chat_id")
            or chat.get("conversation_id")
        )

        title = (
            chat.get("title")
            or chat.get("name")
            or "New chat"
        )

        return {
            "id": chat_id,
            "title": str(title),
        }

    # sqlite3.Row / mapping-like object
    try:

        keys = chat.keys()

        chat_id = None
        title = None

        for key in ["id", "chat_id", "conversation_id"]:
            if key in keys:
                chat_id = chat[key]
                break

        for key in ["title", "name"]:
            if key in keys:
                title = chat[key]
                break

        if chat_id is not None:

            return {
                "id": chat_id,
                "title": str(title or "New chat"),
            }

    except Exception:
        pass

    # Tuple/list fallback
    if isinstance(chat, (tuple, list)):

        if len(chat) >= 2:

            return {
                "id": chat[0],
                "title": str(chat[1] or "New chat"),
            }

        if len(chat) == 1:

            return {
                "id": chat[0],
                "title": "New chat",
            }

    return {
        "id": None,
        "title": "New chat",
    }


def normalize_message(message):
    """
    Convert different possible database message formats
    into:

        {
            "role": ...,
            "content": ...
        }
    """

    if isinstance(message, dict):

        role = message.get("role")
        content = message.get("content")

        return {
            "role": role or "user",
            "content": content or "",
        }

    # sqlite3.Row / mapping-like
    try:

        keys = message.keys()

        role = None
        content = None

        if "role" in keys:
            role = message["role"]

        if "content" in keys:
            content = message["content"]

        if role is not None or content is not None:

            return {
                "role": role or "user",
                "content": content or "",
            }

    except Exception:
        pass

    # Tuple/list fallback
    if isinstance(message, (tuple, list)):

        # Most likely:
        # (id, chat_id, role, content, ...)
        if len(message) >= 4:

            return {
                "role": message[2],
                "content": message[3],
            }

        # Possible:
        # (role, content)
        if len(message) >= 2:

            return {
                "role": message[0],
                "content": message[1],
            }

    return {
        "role": "user",
        "content": "",
    }


def load_chat(chat_id):
    """
    Load a conversation from the database.
    """

    try:

        raw_messages = get_messages(chat_id)

        messages = []

        for message in raw_messages:

            normalized = normalize_message(message)

            if normalized["content"].strip():

                messages.append(normalized)

        st.session_state.chat_id = chat_id
        st.session_state.messages = messages

    except Exception as e:

        st.error(f"Could not load chat: {e}")

        st.session_state.chat_id = chat_id
        st.session_state.messages = []


def create_new_chat():
    """
    Create a new database conversation.
    """

    try:

        new_chat_id = create_chat()

        st.session_state.chat_id = new_chat_id
        st.session_state.messages = []

        st.rerun()

    except Exception as e:

        st.error(f"Could not create a new chat: {e}")


# ============================================================
# INITIAL CHAT
# ============================================================

if st.session_state.chat_id is None:

    try:

        existing_chats = get_chats()

        if existing_chats:

            normalized_chats = [
                normalize_chat(chat)
                for chat in existing_chats
            ]

            normalized_chats = [
                chat
                for chat in normalized_chats
                if chat["id"] is not None
            ]

            if normalized_chats:

                # Use the first/latest chat returned by database
                first_chat = normalized_chats[0]

                load_chat(first_chat["id"])

            else:

                create_new_chat()

        else:

            create_new_chat()

    except Exception as e:

        st.error(f"Could not initialize chats: {e}")

        st.stop()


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
- If the user asks for a long report, provide the actual report rather than discussing whether you should write it.
- If the user asks for code, provide working code.
"""


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       GLOBAL
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       SIDEBAR
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       MAIN TITLE
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       WELCOME
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       CHAT
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       CHAT INPUT
    ------------------------------------------------------- */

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


    /* -------------------------------------------------------
       FOOTER
    ------------------------------------------------------- */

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


    st.divider()


    # --------------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------------

    st.markdown(
        '<div class="sidebar-section">Chat history</div>',
        unsafe_allow_html=True,
    )


    try:

        raw_chats = get_chats()

        chats = [
            normalize_chat(chat)
            for chat in raw_chats
        ]

        chats = [
            chat
            for chat in chats
            if chat["id"] is not None
        ]

    except Exception:

        chats = []


    if not chats:

        st.caption("No conversations yet.")

    else:

        for chat in chats:

            chat_id = chat["id"]
            title = chat["title"]

            if not title.strip():

                title = "New chat"


            # Current conversation indicator
            if chat_id == st.session_state.chat_id:

                label = f"●  {title}"

            else:

                label = f"   {title}"


            if st.button(
                label,
                key=f"chat_{chat_id}",
                use_container_width=True,
            ):

                if chat_id != st.session_state.chat_id:

                    load_chat(chat_id)

                    st.rerun()


    st.divider()


    # --------------------------------------------------------
    # CHAT MANAGEMENT
    # --------------------------------------------------------

    with st.expander("Chat settings"):

        current_chat = None

        for chat in chats:

            if chat["id"] == st.session_state.chat_id:

                current_chat = chat
                break


        if current_chat:

            st.caption(
                f"Current chat: {current_chat['title']}"
            )


            # -----------------------------------------------
            # RENAME
            # -----------------------------------------------

            new_title = st.text_input(
                "Rename chat",
                value=current_chat["title"],
                key=f"rename_{st.session_state.chat_id}",
            )


            if st.button(
                "Save name",
                use_container_width=True,
            ):

                if new_title.strip():

                    try:

                        update_chat_title(
                            st.session_state.chat_id,
                            new_title.strip(),
                        )

                        st.success("Chat renamed.")

                        time.sleep(0.5)

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Could not rename chat: {e}"
                        )


            st.markdown("")


            # -----------------------------------------------
            # DELETE
            # -----------------------------------------------

            if st.button(
                "🗑 Delete current chat",
                use_container_width=True,
            ):

                try:

                    delete_chat(
                        st.session_state.chat_id
                    )

                    remaining_raw = get_chats()

                    remaining = [
                        normalize_chat(chat)
                        for chat in remaining_raw
                    ]

                    remaining = [
                        chat
                        for chat in remaining
                        if chat["id"] is not None
                    ]


                    if remaining:

                        load_chat(
                            remaining[0]["id"]
                        )

                    else:

                        new_id = create_chat()

                        st.session_state.chat_id = new_id
                        st.session_state.messages = []


                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Could not delete chat: {e}"
                    )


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

# IMPORTANT:
# This only appears when the current chat has no messages.

# ============================================================
# WELCOME SCREEN
# ============================================================

if not st.session_state.messages:

    st.markdown(
        '<div class="welcome-container">'
        '<div class="welcome-icon">🤖</div>'
        '<div class="welcome-title">How can I help you today?</div>'
        '<div class="welcome-text">Ask @Rahul-AI anything.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# DISPLAY MESSAGES
# ============================================================

for message in st.session_state.messages:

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
    # USER MESSAGE
    # --------------------------------------------------------

    user_message = {
        "role": "user",
        "content": prompt,
    }


    st.session_state.messages.append(
        user_message
    )


    try:

        save_message(
            st.session_state.chat_id,
            "user",
            prompt,
        )

    except Exception as e:

        st.warning(
            f"Message could not be saved: {e}"
        )


    # --------------------------------------------------------
    # AUTOMATIC CHAT TITLE
    # --------------------------------------------------------

    # If this is the first user message,
    # use it as the conversation title.

    if len(st.session_state.messages) == 1:

        title = prompt.replace(
            "\n",
            " ",
        ).strip()


        if len(title) > 40:

            title = title[:40].rstrip() + "..."


        try:

            update_chat_title(
                st.session_state.chat_id,
                title,
            )

        except Exception:

            pass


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

            # -----------------------------------------------
            # BUILD MESSAGE HISTORY
            # -----------------------------------------------

            api_messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                }
            ]


            api_messages.extend(
                st.session_state.messages
            )


            # -----------------------------------------------
            # RETRY
            # -----------------------------------------------

            max_retries = 3

            stream = None


            for attempt in range(max_retries):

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
                        "overloaded" in error_text
                        or "temporarily" in error_text
                        or "503" in error_text
                        or "502" in error_text
                        or "429" in error_text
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


            # -----------------------------------------------
            # STREAM RESPONSE
            # -----------------------------------------------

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


            # -----------------------------------------------
            # EMPTY RESPONSE
            # -----------------------------------------------

            if not full_response.strip():

                full_response = (
                    "I didn't receive a response "
                    "from Nemotron. Please try again."
                )


            # -----------------------------------------------
            # FINAL RESPONSE
            # -----------------------------------------------

            response_placeholder.markdown(
                full_response
            )


            # -----------------------------------------------
            # SAVE AI RESPONSE
            # -----------------------------------------------

            try:

                save_message(
                    st.session_state.chat_id,
                    "assistant",
                    full_response,
                )

            except Exception as e:

                st.warning(
                    f"Response could not be saved: {e}"
                )


            # Add assistant response to session
            st.session_state.messages.append(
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
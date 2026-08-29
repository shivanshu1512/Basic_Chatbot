import streamlit as st
from backend import chatbot

from langchain_core.messages import HumanMessage, AIMessage
import uuid



# ❌ WRONG:
# def generate_thread_id():
#     thread_id = uuid.uuid4()
#     return thread_id


# ✅ FIX:
# Convert UUID into a string because LangGraph uses thread_id as a string.
def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():

    thread_id = generate_thread_id()

    st.session_state['thread_id'] = thread_id

    add_thread(thread_id)

    st.session_state['message_history'] = []


def add_thread(thread_id):

    if thread_id not in st.session_state['chat_threads']:

        st.session_state['chat_threads'].append(thread_id)


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            'configurable': {
                'thread_id': thread_id
            }
        }
    )

    return state.values.get('messages', [])


# **************************************** Session Setup ******************************


if 'message_history' not in st.session_state:

    st.session_state['message_history'] = []


if 'thread_id' not in st.session_state:

    st.session_state['thread_id'] = generate_thread_id()


if 'chat_threads' not in st.session_state:

    st.session_state['chat_threads'] = []


# Add current thread to the list
add_thread(st.session_state['thread_id'])


# **************************************** Sidebar UI *********************************


st.sidebar.title('LangGraph Chatbot')


# New Chat button
if st.sidebar.button('New Chat'):

    reset_chat()

    # Refresh Streamlit
    st.rerun()


st.sidebar.header('My Conversations')


# Show all conversations
for thread_id in st.session_state['chat_threads'][::-1]:

    if st.sidebar.button(str(thread_id)):

        # Change current thread
        st.session_state['thread_id'] = thread_id

        # Load messages from LangGraph
        messages = load_conversation(thread_id)

        temp_messages = []


        for msg in messages:

            if isinstance(msg, HumanMessage):

                role = 'user'

            elif isinstance(msg, AIMessage):

                role = 'assistant'

            else:

                # Ignore unknown message types
                continue


            temp_messages.append(
                {
                    'role': role,
                    'content': msg.content
                }
            )


        st.session_state['message_history'] = temp_messages

        # Refresh UI
        st.rerun()


# **************************************** Main UI ************************************


st.title("LangGraph Chatbot")


# Display previous conversation
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):

        st.write(message['content'])


# Chat input
user_input = st.chat_input('Type here')


# **************************************** Chat Processing ****************************


if user_input:

    # Add user message to session history
    st.session_state['message_history'].append(
        {
            'role': 'user',
            'content': user_input
        }
    )


    # Display user message
    with st.chat_message('user'):

        st.write(user_input)


    # LangGraph configuration
    CONFIG = {
        'configurable': {
            'thread_id': st.session_state['thread_id']
        }
    }


    # Display assistant message
    with st.chat_message('assistant'):


        # Function for streaming AI response
        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(

                {
                    'messages': [
                        HumanMessage(
                            content=user_input
                        )
                    ]
                },

                config=CONFIG,

                stream_mode='messages'
            ):


                # Only process AI messages
                if isinstance(message_chunk, AIMessage):


                    # Sometimes content can be something other than a string.
                    if isinstance(message_chunk.content, str):

                        yield message_chunk.content


        # Stream response
        ai_message = st.write_stream(
            ai_only_stream()
        )


    # Save assistant response
    st.session_state['message_history'].append(
        {
            'role': 'assistant',
            'content': ai_message
        }
    )
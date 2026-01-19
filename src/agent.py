from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr

# 1. Connect to Ollama
llm = ChatOpenAI(
    model="gemma3:4b", 
    base_url="http://localhost:11434/v1",
    api_key=SecretStr("ollama")
)

def start_chat():
    # 2. Initialize Conversation History
    # We include a SystemMessage to set the persona
    history = [
        SystemMessage(content="You are a helpful and intelligent AI assistant powered by Gemma 3.")
    ]
    
    print("\n💎 --- Gemma 3 Terminal Chat --- 💎")
    print("(Type 'exit' or 'quit' to stop)\n")

    while True:
        try:
            # 3. Get User Input
            user_input = input("User: ")
            
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            # 4. Add User Message to History
            history.append(HumanMessage(content=user_input))

            # 5. Get AI Response
            # We pass the entire list of messages to maintain context
            response = llm.invoke(history)
            
            # 6. Add AI Response to History and Display
            history.append(response)
            print(f"Assistant: {response.content}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            break

if __name__ == "__main__":
    start_chat()
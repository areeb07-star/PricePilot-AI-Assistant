
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

# ==========================================
# 1. LOAD GROQ API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file!")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# ==========================================
# 2. LOAD PRODUCT DATABASE
# ==========================================

with open("products.json", "r", encoding="utf-8") as file:
    products = json.load(file)


# ==========================================
# 3. OUR PYTHON TOOL
# ==========================================

def get_product_price(product_name):

    product_name = product_name.lower().strip()

    if product_name in products:
        return products[product_name]

    return {
        "error": f"Product '{product_name}' was not found."
    }


# ==========================================
# 4. DEFINE TOOL FOR AI
# ==========================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Find the price of a product in the local product database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "Product category such as laptop, phone, mouse or headphones."
                    }
                },
                "required": ["product_name"],
                "additionalProperties": False
            }
        }
    }
]


# ==========================================
# 5. AI FUNCTION WITH TOOL CALLING
# ==========================================

def ask_ai(question):

    print("\nAI is thinking...")

    # STEP 1: Send question and tool to Groq

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": question
            }
        ],
        tools=tools,
        tool_choice="auto"
    )

    message = response.choices[0].message

    # STEP 2: Check whether AI requested a tool

    if message.tool_calls:

        messages = [
            {
                "role": "user",
                "content": question
            },
            message
        ]

        # STEP 3: Execute requested Python tool

        for tool_call in message.tool_calls:

            if tool_call.function.name == "get_product_price":

                print("\nTool called:", tool_call.function.name)

                arguments = json.loads(
                    tool_call.function.arguments
                )

                product_name = arguments["product_name"]

                print("Searching for:", product_name)

                # STEP 4: Run our Python function

                result = get_product_price(product_name)

                print("Tool result:", result)

                # STEP 5: Send tool result back to Groq

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

        # STEP 6: Groq generates the final answer

        final_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages
        )

        print("\nAI:", final_response.choices[0].message.content)

    else:

        print("\nAI:", message.content)


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

print("=" * 45)
print("       PRICEPILOT - AI PRICE ASSISTANT")
print("=" * 45)

while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit", "stop"]:
        print("Thank you for using PricePilot!")
        break

    if not question:
        print("Please enter a question.")
        continue

    try:
        ask_ai(question)

    except Exception as error:
        print("\nError:", error)

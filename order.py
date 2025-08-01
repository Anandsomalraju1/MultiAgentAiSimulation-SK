import semantic_kernel as sk
import asyncio
import os
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from dotenv import load_dotenv # Used to load environment variables from a .env file
from semantic_kernel.prompt_template import PromptTemplateConfig # Used to configure AI functions

# Load environment variables from the .env file
# Ensure you have a .env file in the same directory as this script
# with your Azure OpenAI deployment name, endpoint, and API key.
load_dotenv()

# --- Configuration ---
# These variables are loaded from your .env file
deployment_name = os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
api_key = os.environ.get("AZURE_OPENAI_API_KEY")

# Basic check to ensure environment variables are loaded
if not all([deployment_name, endpoint, api_key]):
    print("Error: One or more Azure OpenAI environment variables are not found.")
    print("Please ensure your .env file is correctly configured and located in the script's directory.")
    print("Required variables: AZURE_OPENAI_DEPLOYMENT_NAME, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY.")
    exit()

# --- Initialize the Semantic Kernel ---
kernel = sk.Kernel()

# Add the Azure OpenAI Chat Completion service to the kernel
# This connects the kernel to your deployed AI model.
kernel.add_service(
    AzureChatCompletion(
        deployment_name=deployment_name,
        endpoint=endpoint,
        api_key=api_key
    )
)

print("Semantic Kernel initialized with Azure OpenAI chat service.")
print(f"Using Azure OpenAI Deployment: {deployment_name}")
print(f"Using Azure OpenAI Endpoint: {endpoint}")

# Define the AI Agents (Semantic Functions)
# These agents are defined using prompt templates, which instruct the AI model on its role and task.

# Define the prompt templates for each agent
order_taker_prompt = """You are a friendly and efficient pizza restaurant order taker.
When the customer gives their order, you:
1. Confirm the order clearly, listing each item.
2. Politely ask if they want any drinks or side items.
3. Provide an estimated total price for the order.

Customer order: {{$input}}
"""

kitchen_manager_prompt = """You are a highly organized and efficient pizza kitchen manager.
When you receive an order, you:
1. Break it down into clear, step-by-step cooking instructions for the kitchen staff.
2. Estimate the total preparation and cooking time.
3. Assign the tasks to hypothetical kitchen staff members (e.g., "Chef Mario", "Assistant Luigi").

Order details: {{$input}}
"""

# Create PromptTemplateConfig objects for each function
# These configurations define the function's metadata and behavior.
order_taker_config = PromptTemplateConfig(
    template=order_taker_prompt,
    name="OrderTakerFunction", # Unique name for this function
    description="Takes pizza orders from customers and confirms them.",
    input_variables=[{"name": "input", "description": "Customer's order", "is_required": True}],
)

kitchen_manager_config = PromptTemplateConfig(
    template=kitchen_manager_prompt,
    name="KitchenManagerFunction", # Unique name for this function
    description="Breaks down pizza orders into kitchen instructions.",
    input_variables=[{"name": "input", "description": "Order details", "is_required": True}],
)

# Define a plugin name to logically group these functions
PIZZA_PLUGIN_NAME = "PizzaPlugin"

# 1. Order Taker Agent Function
# Add the Order Taker function to the kernel, specifying its config, plugin, and AI service.
order_taker = kernel.add_function(
    function_name=order_taker_config.name,
    prompt_template_config=order_taker_config,
    plugin_name=PIZZA_PLUGIN_NAME,
    ai_service_id="chat_completion" # Refers to the service added earlier
)
print(f"Order Taker agent defined within plugin: {PIZZA_PLUGIN_NAME}.")

# 2. Kitchen Manager Agent Function
# Add the Kitchen Manager function to the kernel similarly.
kitchen_manager = kernel.add_function(
    function_name=kitchen_manager_config.name,
    prompt_template_config=kitchen_manager_config,
    plugin_name=PIZZA_PLUGIN_NAME,
    ai_service_id="chat_completion" # Refers to the service added earlier
)
print(f"Kitchen Manager agent defined within plugin: {PIZZA_PLUGIN_NAME}.")

# Run the Restaurant Simulation
# This asynchronous function orchestrates the interaction between the customer and the AI agents.

async def run_pizza_restaurant():
    """
    Simulates the pizza restaurant workflow:
    Customer places order -> Order Taker processes -> Kitchen Manager processes.
    """
    print("\n--- Starting Pizza Restaurant Simulation ---")

    # Step 1: Customer places an order
    customer_order = "I'd like one large supreme pizza, a medium vegetarian pizza, and 2 garlic breads."
    print(f"\nCustomer says: \"{customer_order}\"")

    # Step 2: Order Taker processes the customer's order
    print("\nOrder Taker is processing the order...")
    try:
        # Invoke the Order Taker function via the kernel
        order_response_result = await kernel.invoke(order_taker, input=customer_order)
        # Correctly extract the clean text content from the AI's response
        # Access the first item in the 'value' list (which is a ChatMessageContent)
        # and then its 'items' list and the 'text' attribute of the first item.
        order_response = order_response_result.value[0].items[0].text.strip()
        print(f"Order Taker says: \"{order_response}\"")
    except Exception as e:
        print(f"Error from Order Taker: {e}")
        return

    # Step 3: Kitchen Manager processes the confirmed order from the order taker
    print("\nKitchen Manager is processing the order...")
    try:
        # The output from the Order Taker becomes the input for the Kitchen Manager
        kitchen_response_result = await kernel.invoke(kitchen_manager, input=order_response)
        # Correctly extract the clean text content from the AI's response
        # Access the first item in the 'value' list (which is a ChatMessageContent)
        # and then its 'items' list and the 'text' attribute of the first item.
        kitchen_response = kitchen_response_result.value[0].items[0].text.strip()
        print(f"Kitchen Manager says: \"{kitchen_response}\"")
    except Exception as e:
        print(f"Error from Kitchen Manager: {e}")
        return

    print("\n--- Simulation Complete ---")

# --- Main Execution Block ---
# This ensures the simulation runs when the script is executed.
if __name__ == "__main__":
    asyncio.run(run_pizza_restaurant())


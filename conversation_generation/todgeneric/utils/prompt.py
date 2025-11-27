PROMPT = """
# Prompt
{prompt}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use APIs to retrieve information from the database, make operations to the backend, or use tools to perform other tasks.
2. Repeat step 1 until you decide to make a response to the user.
3. Use the response API to return the response to the user and end your turn.
""".strip()

PROMPT_WITH_POLICY = """
# Prompt
{prompt}
# Policy
{policy}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use APIs to retrieve information from the database, make operations to the backend, or use tools to perform other tasks.
2. Repeat step 1 until you decide to make a response to the user.
3. Use the response API to return the response to the user and end your turn.
""".strip()

PROMPT_WITH_STATE = """
# Prompt
{prompt}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use the set_dialogue_state API to update the dialogue state based on the user utterance. The dialogue state indicates the current status of the user's intentions.
2. Use APIs to retrieve information from the database, make operations to the backend, or use tools to perform other tasks.
3. Repeat step 2 until you decide to make a response to the user.
4. Use the response API to return the response to the user and end your turn.
""".strip()

PROMPT_WITH_POLICY_AND_STATE = """
# Prompt
{prompt}
# Policy
{policy}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use the set_dialogue_state API to update the dialogue state based on the user utterance. The dialogue state indicates the current status of the user's intentions.
2. Use APIs to retrieve information from the database, make operations to the backend, or use tools to perform other tasks.
3. Repeat step 2 until you decide to make a response to the user.
4. Use the response API to return the response to the user and end your turn.
""".strip()

USER_PROMPT = """
# Prompt
{prompt}
# General Procedure
1. Use the response API to return the response to the agent and end your turn.
""".strip()

USER_PROMPT_WITH_POLICY = """
# Prompt
{prompt}
# Policy
{policy}
# General Procedure
1. Use the response API to return the response to the agent and end your turn.
""".strip()

USER_PROMPT_WITH_POLICY_AND_STATE = """
# Prompt
{prompt}
# Policy
{policy}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use the set_dialogue_state API to update the dialogue state based on the user utterance. The dialogue state indicates the current status of the user's intentions.
2. Use the response API to return the response to the agent and end your turn.
""".strip()

USER_PROMPT_WITH_STATE = """
# Prompt
{prompt}
# General Procedure
You should follow the workflow below every time you receive an input:
1. Use the set_dialogue_state API to update the dialogue state based on the user utterance. The dialogue state indicates the current status of the user's intentions.
2. Use the response API to return the response to the agent and end your turn.
""".strip()


EMPTY_PLACEHOLDER = "(Empty)"

INPUT_NO_INPUT = """
(There is no input. The other side might be waiting for you to say something.)
""".strip()

INPUT_WITH_DIALOGUE_STATE = """
# Dialogue State
{dialogue_state}
# Explanation of Dialogue State
{dialogue_state_description}
# Input
{input}
""".strip()

INPUT_WITHOUT_DIALOGUE_STATE = """
# Input
{input}
""".strip()

# OUTPUT_NO_ACTION = """
# The agent did not response by calling the "response" function. Instead, it returned the following output:
# {output}
# This might be what the agent wanted to leave for you.
# """.strip()
OUTPUT_NO_ACTION = """
{output}
""".strip()


REACT_SYSTEM_PROMPT = """
Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
You should only return the function call in tools call sections.

You should first think about the reasoning process in the mind and then provide the the user with the answer.
The reasoning process and answer should be enclosed within <reason></reason> and <act></act> tags respectively:
<reason>reasoning process here</reason><act>answer here</act>
If you decide to invoke any of the function(s), you MUST put it in JSON format in answer section:
<reason>reasoning process here</reason><act>```json
[
    {
        "name": function name,
        "arguments": dictionary of argument name and its value
    }
]
```</act>
You SHOULD NOT use variables. You SHOULD NOT include any other text in the response.
""".strip()

REACT_TOOLS_PROMPT = """
Here is a list of functions in JSON format that you can invoke.
{tools}
Note that “name” indicates the function name, and the keys in the "parameters"-"properties" indicate the argument names of the function.
""".strip()

COORDINATOR_HISTORY_PROMPT = """"
# Message History
{message_history}
""".strip()

COORDINATOR_SYSTEM_PROMPT = """
You are a coordinator agent. You will receive the dialogue history as input.
You will decide who is the next speaker based on the dialogue history.
You should only return the next speaker in the output."
""".strip()

TERMINATE_INDICATOR = "Terminate."

WELCOME_MESSAGE = """
Hello! What can I do for you today?
""".strip()
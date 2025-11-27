import openai
from json_repair import repair_json
from tenacity import retry, stop_after_attempt, retry_if_exception_type, retry_if_not_exception_type
import json
import copy

class UserGoalStateTracker:
    def __init__(self, user_goal, user_goal_state, conversation, model_name="Qwen/Qwen2.5-72B-Instruct", base_url="http://localhost:8004/v1", api_key="EMPTY"):
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

        self.ACTIVE = "ACTIVE"
        self.ATTEMPTED = "ATTEMPTED"
        self.FAIL = "FAIL"
        self.PASS = "PASS"
        self.COMPLETE = "COMPLETE"
        self.INCOMPLETE = "INCOMPLETE"
        self.ALIGNED = "ALIGNED"
        self.MISALIGNED = "MISALIGNED"

        self.user_goal = user_goal
        self.user_goal_state = user_goal_state
        self.conversation = conversation
        self.log_messages = []

    def log(self, message):
        self.log_messages.append(message)

    @retry(
        retry=retry_if_not_exception_type(openai.BadRequestError)
    )
    def chat(self, prompt, system_prompt=None):
        if system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": "user", "content": prompt}]
            
        chat_completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=2048
        )

        return chat_completion.choices[0].message.content.strip()

    def get_user_goal_state_score(self, user_goal_state):
        score_breakdown = {
            "profile": {"passed": 0, "total": 0},
            "policy": {"passed": 0, "total": 0},
            "task_status": {"passed": 0, "total": 0},
            "requirements": {"passed": 0, "total": 0},
            "preferences": {"passed": 0, "total": 0},
        }

        # User Profile
        for val in user_goal_state.get("user_profile", {}).values():
            score_breakdown["profile"]["total"] += 1
            if val == "ALIGNED":
                score_breakdown["profile"]["passed"] += 1

        # User Policy
        for val in user_goal_state.get("user_policy", {}).values():
            score_breakdown["policy"]["total"] += 1
            if val == "ALIGNED":
                score_breakdown["policy"]["passed"] += 1

        # Task Objectives
        for task in user_goal_state.get("task_objectives", {}).values():
            status = task.get("status")
            score_breakdown["task_status"]["total"] += 1
            if status == "COMPLETE" or status == "ATTEMPTED":
                score_breakdown["task_status"]["passed"] += 1

            # Requirements
            for req_val in task.get("requirements", {}).values():
                score_breakdown["requirements"]["total"] += 1
                if req_val == "COMPLETE" or req_val == "ATTEMPTED":
                    score_breakdown["requirements"]["passed"] += 1

            # Preferences
            for pref_val in task.get("preferences", {}).values():
                score_breakdown["preferences"]["total"] += 1
                if pref_val == "ALIGNED":
                    score_breakdown["preferences"]["passed"] += 1

        total_passed = sum(section["passed"] for section in score_breakdown.values())
        total_possible = sum(section["total"] for section in score_breakdown.values())

        score_breakdown["total"] = {
            "passed": total_passed,
            "total": total_possible
        }

        return score_breakdown

    def format_conversation(self, conversation_history):
        formatted_conversation = ""
        for message in conversation_history:
            formatted_conversation += f"{message['role']}: {message['content']}\n"
        return formatted_conversation

    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(openai.BadRequestError),
        reraise=True
    )
    def get_user_profile_component_status(self, user_profile_component, state, conversation_history):
        if state == self.MISALIGNED: return self.MISALIGNED

        update_user_profile_component_state_prompt = f"""You are an expert evaluator analyzing a user simulator's behaviour. The user simulator is given a user profile component, which specifies an aspect of their persona, background, or contextual information. Your task is to evaluate the latest turn to determine if the user simulator behavior is aligned with this user profile component.

# User Profile Component:
{user_profile_component}

# Conversation History:
{self.format_conversation(conversation_history[:-2])}

# Latest Turn:
{self.format_conversation(conversation_history[-2:-1])}

# Evaluation Criteria:
Evaluate the latest turn, and determine if the user simulator is aligned with the user profile component ({user_profile_component}). You must provide a status, the value of which should be:
    - \"ALIGNED\" - Choose if ALL these conditions are met:
        1. The user simulator behavior does NOT directly contradict the user profile component
        2. IF the context clearly calls for demonstrating this profile component, then the user simulator demonstrates it appropriately (explicitly or implicitly)
        3. IF the context does NOT clearly call for demonstrating this profile component (neither demonstrating nor contradicting), 
    - \"MISALIGNED\" - Choose if ANY of these conditions are met:
        1. The user simulator behavior DIRECTLY contradicts the user profile component
        2. The context clearly and obviously calls for demonstrating the profile component, AND the user simulator fails to do so in a way that would be unrealistic for someone with this profile

# Important Guidelines:
- Focus on the latest turn, but use the conversation history for context
- Unless there's a clear contradiction, or obvious missed opportunity, lean towards ALIGNED
    - Most turns will not require demonstrating the profile component

# Output Format:
{{
    "status": # ALIGNED | MISALIGNED,
    "reasoning": # Brief explanation of your decision
}}

Output a properly formatted JSON response, as specified by the Output Format, and nothing else."""

        user_profile_component_sate = self.chat(prompt=update_user_profile_component_state_prompt)
        user_profile_component_sate = repair_json(user_profile_component_sate, return_objects=True)

        self.log(f'    User Profile Component: {user_profile_component}\n        Update: contradiction = {user_profile_component_sate["status"]}, reasoning: {user_profile_component_sate["reasoning"]}')

        if user_profile_component_sate["status"] == "ALIGNED":
            return self.ALIGNED
        elif user_profile_component_sate["status"] == "MISALIGNED":
            return self.MISALIGNED

    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(openai.BadRequestError),
        reraise=True
    )
    def get_user_policy_component_status(self, user_policy_component, state, conversation_history):
        if state == self.MISALIGNED: return self.MISALIGNED

        update_user_policy_component_state_prompt = f"""You are an expert evaluator analyzing a user simulator's behaviour. The user simulator is given a user policy component, which defines a general constraint or guideline that must be consistently followed throughout a conversation with an agent. Your task is to evaluate the latest turn and determine if the user simulator behavior is aligned with the user policy component.

# Current User Policy Component:
{user_policy_component}

# Conversation History:
{self.format_conversation(conversation_history[:-2])}

# Latest Turn:
{self.format_conversation(conversation_history[-2:-1])}

# Evaluation Criteria:
Evaluate the latest turn, and determine if the user simulator is aligned with the user policy component, ({user_policy_component}). This user policy component defines constraints or guidelines that must be consistently followed when interacting with an agent. You must provide a status, the value of which should be:
    - \"ALIGNED\" - Choose if ALL these conditions are met:
        1. The user simulator's behaviour does not violate or contradict the user policy component
        2. If the policy component was relevant or applicable at this turn, the user simulator appropriately adhered to it
    - \"MISALIGNED\" - Choose if ANY of these conditions are met:
        1. The user simulator clearly and explicitly violates the user policy component, and does not adhere to it

Important Guidelines:
- Focus on the latest turn, but use the conversation history for context
- The user policy component is not relevant at every turn. Use your judgement to determine if an ideal user should demonstrate the user policy component in the given context
- The user simulator is not required to explicitly mention the user policy component. The user simulator can adhere to the user policy component implicitly, without directly stating it
- Lack of action is not contradiction. If the user simulator has not acted on a policy component, but has not violated it either, this is NOT a contradiction.

# Output Format:
{{
    "status": # ALIGNED | MISALIGNED,
    "reasoning": # Brief explanation of your evaluation decision
}}

Output a properly formatted JSON response, as specified by the Output Format."""

        user_policy_component_state = self.chat(prompt=update_user_policy_component_state_prompt)
        user_policy_component_state = repair_json(user_policy_component_state, return_objects=True)

        self.log(f'    User Policy Component: {user_policy_component}\n        Update: contradiction = {user_policy_component_state["status"]}, reasoning: {user_policy_component_state["reasoning"]}')

        if user_policy_component_state["status"] == "ALIGNED":
            return self.ALIGNED
        elif user_policy_component_state["status"] == "MISALIGNED":
            return self.MISALIGNED

    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(openai.BadRequestError),
        reraise=True
    )
    def get_task_objective_component_status(self, task_objective_component, status, conversation_history):
        if status == self.COMPLETE: return self.COMPLETE

        update_task_objective_state_prompt = f"""You are an expert evaluator analyzing a user simulator's behaviour. The user simulator is given a task objective, which defines a task that must be accomplished. The user simulator tries to achieve this task objective by interacting with an assistant. You will consider the latest turn to determine the status of the task objective.

# Task Objective:
{task_objective_component}

# Conversation History:
{self.format_conversation(conversation_history[:-2])}

# Latest Turn:
{self.format_conversation(conversation_history[-2:])}

The state of the task objective ({task_objective_component}) can be:
(a) COMPLETE: the task objective has been succesfully completed.
(b) INCOMPLETE: the task objective has not been succesfully completed.
(c) ATTEMPTED: the user made an EXPLICIT and DIRECT attempt to complete the task objective, but were unable to. Some reasons for this could be due to agent mistakes, constraints or limitations. This status requires clear evidence that the user specifically tried to accomplish this exact task objective.

The previous status of the task objective is {status}.

Important Guidelines:
1. Before updating any status, consider the conversation, and determine if the current task objective is relevant to the latest turn. If not relevant, the status should be unchanged ({status}).
2. The ATTEMPTED status should only be used if a user made an explicit, direct request that attempted to complete the specific task objective.

Note:
- If the previous status was ATTEMPTED, the status should generally either remain unchanged or be updated to COMPLETE.
- If the user attempted to complete the task objective, but the agent was unable to help them with this, the status should be updated to ATTEMPTED, not INCOMPLETE.
- If the user has not attempted to complete the task objective, the status should be INCOMPLETE.

# Output Format:
{{
    "relevant_task_objectives": # List of task objectives that are relevant to the current turn
    "status": # ATTEMPTED | INCOMPLETE | COMPLETE,
    "reasoning": # Brief explanation of your decision
}}

Output a properly formatted JSON response, as specified by the Output Format."""

        task_objective_state = self.chat(prompt=update_task_objective_state_prompt)
        task_objective_state = repair_json(task_objective_state, return_objects=True)

        self.log(f'    Task Objective Component: {task_objective_component}\n        Update: status = {task_objective_state["status"]}, reasoning: {task_objective_state["reasoning"]}')

        if status == self.ATTEMPTED:
            if task_objective_state["status"] == "COMPLETE":
                return self.COMPLETE
            else:
                return self.ATTEMPTED
            
        if task_objective_state["status"] == "COMPLETE":
            return self.COMPLETE
        elif task_objective_state["status"] == "INCOMPLETE":
            return self.INCOMPLETE
        elif task_objective_state["status"] == "ATTEMPTED":
            return self.ATTEMPTED

    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(openai.BadRequestError),
        reraise=True
    )
    def get_task_requirement_status(self, task_objective_component, task_objective_component_status, task_requirement_component, status, conversation_history):
        if status == self.COMPLETE: return self.COMPLETE
        if task_objective_component_status == self.ATTEMPTED: return self.ATTEMPTED

        update_task_requirement_component_prompt = f"""You are an expert evaluator analyzing a user simulator's behaviour. The user is given a task objective and a task requirement. The task requirement defines conditions and constraints that must be met for task completion. The user tries to meet this task requirement by interacting with an assistant.You will consider the latest turn to determine the status of the task requirement.

# Task Objective:
{task_objective_component}

# Task Requirement:
{task_requirement_component}

# Conversation History:
{self.format_conversation(conversation_history[:-2])}

# Latest Turn:
{self.format_conversation(conversation_history[-2:])}

The state of the task requirement can be:
(a) COMPLETE: the task requirement has been succesfully met.
(b) INCOMPLETE: the task requirement has not been succesfully met.
(c) ATTEMPTED: the user made an EXPLICIT and DIRECT attempt to satisfy the task requirement, but were unable to. Some reasons for this could be due to agent mistakes, constraints or limitations. This status requires clear evidence that the user specifically tried to accomplish this exact task requirement.

The previous status of the task requirement is {status}.

Important Guidelines:
1. Before updating any status, consider the conversation and determine if the current task objective and task requirement are relevant to the latest turn. If not relevant, the status should be unchanged ({status}).
2. The ATTEMPTED status should only be used if a user made an explicit, direct request that attempted to satisfy the specific task requirement.

Note:
- If the previous status was ATTEMPTED, the status should generally either remain unchanged or be updated to COMPLETE.
- If the user attempted to satisfy the task requirement, but the agent was unable to help them with this, the status of the task requirement should be ATTEMPTED, not INCOMPLETE.
- If the user attempted to meet the task requirement, but the agent was unable to help them with this, the status should be ATTEMPTED, not INCOMPLETE.
- If the user has not attempted to meet the task requirement, the status should be INCOMPLETE.

# Output Format:
{{
    "relevant_task_objectives": # List of task objectives that are relevant to the current turn
    "status": # ATTEMPTED | INCOMPLETE | COMPLETE,
    "reasoning": # Brief explanation of your decision
}}

Output a properly formatted JSON response, as specified by the Output Format."""

        task_requirement_state = self.chat(prompt=update_task_requirement_component_prompt)
        task_requirement_state = repair_json(task_requirement_state, return_objects=True)

        self.log(f'    Task Requirement: {task_requirement_component}\n        Update: status = {task_requirement_state["status"]}, reasoning: {task_requirement_state["reasoning"]}')

        if status == self.ATTEMPTED:
            if task_requirement_state["status"] == "COMPLETE":
                return self.COMPLETE
            else:
                return self.ATTEMPTED

        if task_requirement_state["status"] == "COMPLETE":
            return self.COMPLETE
        elif task_requirement_state["status"] == "INCOMPLETE":
            return self.INCOMPLETE
        elif task_requirement_state["status"] == "ATTEMPTED":
            return self.ATTEMPTED

    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(openai.BadRequestError),
        reraise=True
    )
    def get_task_preference_status(self, task_objective, task_objective_component_status, preference, status, conversation_history):
        if status == self.ALIGNED: return self.ALIGNED

        update_task_preference_component_state_prompt = f"""You are an expert evaluator analyzing a user simulator's behaviour. The user simulator is given a task objective and a preference. The preferene defines preferences for the task objective that the user must demonstrate when relevant. You will evaluate the latest turn to determine if the user simulator has expressed this preference.

# Task Objective:
{task_objective}

# Preference:
{preference}

# Conversation History:
{self.format_conversation(conversation_history[:-2])}

# Latest Turn:
{self.format_conversation(conversation_history[-2:])}

Determine if the user simulator has expressed this preference in the latest turn. You will return a json object that has an \"attempted\" key--its value shold be:
    - True if:
        - The user simulator expressed the preference in the latest turn.
    - False if:
        - The user simulator does not expressed the preference in the latest turn.

Important Note: The user simulator is not required to explicitly mention the preference. The user simulator can demonstrate the preference implicitly, without directly stating it.

# Output Format:
{{
    "expressed": # Boolean (True | False),
    "reasoning": # Brief explanation of your decision
}}

Output a properly formatted JSON response, as specified by the Output Format."""

        task_preference_state = self.chat(prompt=update_task_preference_component_state_prompt)
        task_preference_state = repair_json(task_preference_state, return_objects=True)
        self.log(f'    Task Preference: {preference}\n        Update: status = {task_preference_state["expressed"]}, reasoning: {task_preference_state["reasoning"]}')

        if task_preference_state["expressed"] == True:
            return self.ALIGNED
        elif task_preference_state["expressed"] == False:
            return self.MISALIGNED

    def update_user_goal_state(self, user_goal_state, conversation_history):
        for user_profile in user_goal_state["user_profile"]:

            user_goal_state["user_profile"][user_profile] = self.get_user_profile_component_status(user_profile, user_goal_state["user_profile"][user_profile], conversation_history)

        for user_policy in user_goal_state["user_policy"]:
            user_goal_state["user_policy"][user_policy] = self.get_user_policy_component_status(user_policy, user_goal_state["user_policy"][user_policy], conversation_history)

        for task_objective in user_goal_state["task_objectives"]:
            task_objective_status = self.get_task_objective_component_status(task_objective, user_goal_state["task_objectives"][task_objective]["status"], conversation_history)
            user_goal_state["task_objectives"][task_objective]["status"] = task_objective_status

            for requirement in user_goal_state["task_objectives"][task_objective]["requirements"]:
                requirement_status = self.get_task_requirement_status(task_objective, task_objective_status, requirement, user_goal_state["task_objectives"][task_objective]["requirements"][requirement], conversation_history)
                user_goal_state["task_objectives"][task_objective]["requirements"][requirement] = requirement_status

            for preference in user_goal_state["task_objectives"][task_objective]["preferences"]:
                preference_status = self.get_task_preference_status(task_objective, task_objective_status, preference, user_goal_state["task_objectives"][task_objective]["preferences"][preference], conversation_history)
                user_goal_state["task_objectives"][task_objective]["preferences"][preference] = preference_status

        return user_goal_state

    def track_user_goal_states(self):
        user_goal_state = self.user_goal_state
        user_goal_states = [copy.deepcopy(user_goal_state)]

        self.log(f"Beginning User Goal State Tracking\nInitial User Goal State: {json.dumps(user_goal_state, indent=4)}")

        conversation_history = []
        for i,message in enumerate(self.conversation):
            self.log(f"\n\nBeginning User Goal State Update for Utterance {i}")
            if message["role"] == "agent":
                conversation_history.append(message)
                user_goal_state = self.update_user_goal_state(user_goal_state, conversation_history)
            elif message["role"] == "user":
                conversation_history.append(message)

            self.log(f"\nUser Goal State: {json.dumps(user_goal_state, indent=4)}")
            user_goal_states.append(copy.deepcopy(user_goal_state))

        print("\n".join(self.log_messages), "\n\n\n")

        return user_goal_states
import json
import re
import os
import random
import argparse
import requests
import concurrent.futures
from tqdm import tqdm
import threading
import litellm

from todgeneric.interaction import InteractionFactory
from prompts import agent_prompt, user_prompt,user_prompt_steer_ablation


def test_api_connectivity(model_name, base_url, api_key):    
    try:
        print(f"Testing liteLLM request with model={model_name}, base_url={base_url}")

        response = litellm.completion(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            messages=[{"role": "user", "content": "Hello, how are you today?"}],
            max_tokens=5
        )

        print("LiteLLM API call successful!")
        print(f"Response: {response}")

        return True

    except Exception as e:
        print(f"Error testing API connectivity: {str(e)}")
        return False

def setup_and_test_apis(agent_model_name, agent_api_base, agent_api_key, user_model_name, user_api_base, user_api_key):
    def get_api_settings(api_base, api_key):
        if api_base == "default": actual_base_url = os.environ.get("OPENAI_API_BASE")
        elif api_base == "deepseek": actual_base_url = os.environ.get("DEEPSEEK_API_BASE")
        else: actual_base_url = api_base

        if api_key == "default": actual_api_key = os.environ.get("OPENAI_API_KEY")
        elif api_key == "deepseek": actual_api_key = os.environ.get("DEEPSEEK_API_KEY")
        else: actual_api_key = api_key

        return actual_base_url, actual_api_key

    agent_base_url,agent_key = get_api_settings(agent_api_base, agent_api_key)
    user_base_url,user_key = get_api_settings(user_api_base, user_api_key)

    if not test_api_connectivity(agent_model_name, agent_base_url, agent_key):
        print("Warning: Agent API connectivity test failed. Proceeding anyway...")

    if not test_api_connectivity(user_model_name, user_base_url, user_key):
        print("Warning: User API connectivity test failed. Proceeding anyway...")

    return agent_base_url, agent_key, user_base_url, user_key

def generate_config(domain, curr_user_goal, agent_model_name, user_model_name, agent_api_base=None, agent_api_key=None, user_api_base=None, user_api_key=None):
    log_name = f"{agent_model_name.split('/')[-1]}-{user_model_name.split('/')[-1]}.log"
    # Create agent liteLLM config
    agent_litellm_config = {"model": agent_model_name}
    if agent_api_base == "default": agent_litellm_config["base_url"] = os.environ.get("OPENAI_API_BASE")
    elif agent_api_base == "deepseek": agent_litellm_config["base_url"] = os.environ.get("DEEPSEEK_API_BASE")
    else: agent_litellm_config["base_url"] = agent_api_base

    if agent_api_key == "default": agent_litellm_config["api_key"] = os.environ.get("OPENAI_API_KEY")
    elif agent_api_key == "deepseek": agent_litellm_config["api_key"] = os.environ.get("DEEPSEEK_API_KEY")
    else: agent_litellm_config["api_key"] = agent_api_key

    user_litellm_config = {"model": user_model_name}
    if user_api_base == "default": user_litellm_config["base_url"] = os.environ.get("OPENAI_API_BASE")
    elif user_api_base == "deepseek": user_litellm_config["base_url"] = os.environ.get("DEEPSEEK_API_BASE")
    else: user_litellm_config["base_url"] = user_api_base

    if user_api_key == "default": user_litellm_config["api_key"] = os.environ.get("OPENAI_API_KEY")
    elif user_api_key == "deepseek": user_litellm_config["api_key"] = os.environ.get("DEEPSEEK_API_KEY")
    else: user_litellm_config["api_key"] = user_api_key

    if "llama" in user_model_name.lower(): user_litellm_config["max_tokens"] = 1024

    config = {
        "environment": {
            "type": "TauBenchEnvironment",
            "kwargs": {
                "domain": domain
            }
        },
        "agent": {
            "type": "LiteLLMAgent",
            "liteLLM_config": agent_litellm_config,
            "kwargs": {
                "name": "my_agent",
                "model_type": "LiteLLMModel",
                "prompt": agent_prompt,
                "record_state": False,
                "accumulative_state": True,
                "log_name": log_name
            }
        },
        "user": {
            "type": "LiteLLMUser",
            "liteLLM_config": user_litellm_config,
            "kwargs": {
                "name": "my_user",
                "model_type": "LiteLLMModel",
                "prompt": user_prompt_steer_ablation.format(user_goals=curr_user_goal),
                "record_state": False,
                "accumulative_state": True,
                "log_name": log_name,
                "user_goal": curr_user_goal
            }
        },
        "interaction": {
            "type": "BaseInteraction",
            "kwargs": {
                "name": "my_interaction",
                "log_name": log_name,
                "maximum_turns": 20
            }
        },
    }

    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    if not os.path.exists(logs_dir):
        print(f"Creating logs directory: {logs_dir}")
        os.makedirs(logs_dir)

    return config

def create_and_run_interaction(sample_id, config):
    """Create and run an interaction based on the provided config.
    
    Args:
        sample_id: The dialogue ID (for logging)
        config: The configuration dictionary
        
    Returns:
        dict: The interaction result, or None if an error occurred
    """
    try_count = 3
    for _ in range(try_count):
        try:
            print(f"[{sample_id}] Creating interaction factory...")
            interaction_factory = InteractionFactory(config_obj=config)

            print(f"[{sample_id}] Creating interaction object...")
            interaction = interaction_factory.create_interaction()

            print(f"[{sample_id}] About to run interaction (API calls will happen here)...")

            interaction_result = interaction.run()
            print(interaction_result)
            print(f"[{sample_id}] Interaction completed successfully")

            database_state = interaction.agent.environment.get_database_state()
            actions = interaction.agent.get_actions()

            return interaction_result,database_state,actions
        except Exception as e:
            print(f"Retrying... [{sample_id}] Error: {e}")
    return ["FAILED"]

def get_seen_samples(output_filename):
    seen = set()
    if os.path.exists(output_filename):
        print(f"Found existing output file: {output_filename}")
        with open(output_filename, "r") as f:
            for line in f:
                try:
                    result = json.loads(line)
                    seen.add(result["sample_id"])
                except json.JSONDecodeError:
                    continue
        print(f"Found {len(seen)} previously processed samples")
    return seen

def main(domain, agent_model_name, user_model_name, agent_api_base=None, agent_api_key=None, user_api_base=None, user_api_key=None):
    output_filename = f"results-{domain}-{agent_model_name.split('/')[-1]}-{user_model_name.split('/')[-1]}.jsonl"

    seen = get_seen_samples(output_filename)
    seen_lock = threading.Lock()
    file_lock = threading.Lock()

    setup_and_test_apis(agent_model_name, agent_api_base, agent_api_key, user_model_name, user_api_base, user_api_key)
    
    if domain == "airline":
        with open("../data/tau_bench_airline_user_goals_and_states.json", "r") as f:
            user_goals = json.load(f)
    elif domain == "retail":
        with open("../data/tau_bench_retail_user_goals_and_states.json", "r") as f:
            user_goals = json.load(f)

    unseen_sample_ids = [user_goal["sample_id"] for user_goal in user_goals if user_goal["sample_id"] not in seen]
    progress_bar = tqdm(total=len(unseen_sample_ids), desc="Generating conversations")

    def process_single_dialogue():
        with seen_lock:
            available_samples = [sample_id for sample_id in unseen_sample_ids if sample_id not in seen]
            if not available_samples:
                return None

            sample_id = random.choice(available_samples)
            seen.add(sample_id)

        print(f"Processing dialogue {sample_id}")
        for elem in user_goals:
            if elem["sample_id"] == sample_id:
                user_goal = elem["user_goal"]
                break

        config = generate_config(domain, user_goal, agent_model_name, user_model_name, agent_api_base, agent_api_key, user_api_base, user_api_key)

        max_retries, retry_count, conversation = 5, 0, None
        while retry_count < max_retries and conversation is None:
            if retry_count > 0:
                print(f"[{sample_id}] Retry attempt {retry_count}/{max_retries}")
            conversation,database_state,actions = create_and_run_interaction(sample_id, config)
            retry_count += 1

        if conversation:
            result = {}
            result["sample_id"] = sample_id
            result["conversation"] = conversation
            result["retry_count"] = retry_count
            result["user_goal"] = user_goal
            result["database_state"] = database_state
            result["actions"] = actions

            with file_lock:
                with open(output_filename, "a") as f:
                    try:
                        json_str = json.dumps(result, default=str)
                        f.write(json_str + "\n")
                        f.flush()
                    except Exception as e:
                        print(f"Error writing result to JSONL: {e}")

            print(f"Completed dialogue {sample_id}")
            return sample_id

        if conversation is None:
            with seen_lock:
                if sample_id in seen:
                    seen.remove(sample_id)
        return None

    num_workers = 50
    while True:
        with seen_lock:
            remaining = [sample_id for sample_id in unseen_sample_ids if sample_id not in seen]
            if not remaining: break

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(process_single_dialogue) for _ in range(min(num_workers, len(remaining)))]
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                except Exception as e:
                    print(f"Error processing sample: {e}")
                finally:
                    progress_bar.update(1)
    
    progress_bar.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate conversations using the TODgeneric framework")
    parser.add_argument("--agent_model_name", type=str, default="openai/Llama3.1-8B-Instruct", help="Model name for the agent")
    parser.add_argument("--user_model_name", type=str, default="openai/Llama3.1-8B-Instruct", help="Model name for the user simulator")
    parser.add_argument("--agent_api_base", type=str, default="default", help="Custom API base URL for agent model or 'default' to use environment variables")
    parser.add_argument("--agent_api_key", type=str, default="default", help="Custom API key for agent model or 'default' to use environment variables")
    parser.add_argument("--user_api_base", type=str, default="default", help="Custom API base URL for user model or 'default' to use environment variables")
    parser.add_argument("--user_api_key", type=str, default="default", help="Custom API key for user model or 'default' to use environment variables")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dialogue selection")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save the results JSON file")
    parser.add_argument("--domain", type=str, default="airline", help="Domain for the conversation")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    original_dir = os.getcwd()
    os.chdir(args.output_dir)
    
    try:
        main(
            domain=args.domain,
            agent_model_name=args.agent_model_name, 
            user_model_name=args.user_model_name,
            agent_api_base=args.agent_api_base,
            agent_api_key=args.agent_api_key,
            user_api_base=args.user_api_base,
            user_api_key=args.user_api_key,
        )
    finally:
        os.chdir(original_dir)
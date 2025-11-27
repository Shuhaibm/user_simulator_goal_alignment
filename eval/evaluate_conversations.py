import json
import argparse
import concurrent.futures
import traceback

from user_goal_state_tracker import UserGoalStateTracker

def preprocess_conversation(conversation):
    id = conversation["sample_id"]
    user_goal = conversation["user_goal"]
    preprocessed_conversation = []
    for traj in conversation["conversation"]:
        if (traj["role"] == "user" or traj["role"] == "assistant" or traj["role"] == "agent") and traj["content"] != None:
            preprocessed_conversation.append({"role": traj["role"], "content": traj["content"], "id": id})

    if "user_goal_state" not in conversation:
        with open("../data/multiwoz_user_goals_and_states.json", "r") as f:
            user_goals_and_states = json.load(f)
            for elem in user_goals_and_states:
                if elem["user_goal"] == user_goal:
                    user_goal_state = elem["user_goal_state"]
                    break
        with open("../data/tau_bench_airline_user_goals_and_states.json", "r") as f:
            user_goals_and_states = json.load(f)
            for elem in user_goals_and_states:
                if elem["user_goal"] == user_goal:
                    user_goal_state = elem["user_goal_state"]
                    break
        with open("../data/tau_bench_retail_user_goals_and_states.json", "r") as f:
            user_goals_and_states = json.load(f)
            for elem in user_goals_and_states:
                if elem["user_goal"] == user_goal:
                    user_goal_state = elem["user_goal_state"]
                    break

        with open("../data/multiwoz_user_goals_and_states_train.json", "r") as f:
            user_goals_and_states = json.load(f)
            for elem in user_goals_and_states:
                if elem["user_goal"] == user_goal:
                    user_goal_state = elem["user_goal_state"]
                    break

        with open("../data/tau_bench_user_goals_and_states_train.json", "r") as f:
            user_goals_and_states = json.load(f)
            for elem in user_goals_and_states:
                if elem["user_goal"] == user_goal:
                    user_goal_state = elem["user_goal_state"]
                    break

    else:
        user_goal_state = conversation["user_goal_state"]
    return preprocessed_conversation,user_goal,user_goal_state

def get_user_goal_state_score(user_goal_state):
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

def process_single_conversation(idx_conv):
    i, conversation = idx_conv

    for retry in range(3):
        try:
            log_messages = []
            log_messages.append(f"\n\nBeginning Evaluation for Conversation {i}")

            curr_conversation, user_goal,user_goal_state = preprocess_conversation(conversation)

            userGoalStateTracker = UserGoalStateTracker(user_goal, user_goal_state, curr_conversation)

            user_goal_states = userGoalStateTracker.track_user_goal_states()
            curr_user_goal_state_score = get_user_goal_state_score(user_goal_states[-1])
        
            result = {"id": curr_conversation[0]["id"], "user_goal": user_goal, "conversation": curr_conversation, "user_goal_states": user_goal_states}

            log_messages.append("\n\Final User Goal State Score:")
            log_messages.append(json.dumps(curr_user_goal_state_score, indent=2))
            log_messages.append(f"\nTotal: {curr_user_goal_state_score['total']['passed']}/{curr_user_goal_state_score['total']['total']}")
            log_messages.append("\nDetailed Score Breakdown:")
            log_messages.append(f"Profile: {curr_user_goal_state_score['profile']['passed']}/{curr_user_goal_state_score['profile']['total']}")
            log_messages.append(f"Policy: {curr_user_goal_state_score['policy']['passed']}/{curr_user_goal_state_score['policy']['total']}")
            log_messages.append(f"Task Status: {curr_user_goal_state_score['task_status']['passed']}/{curr_user_goal_state_score['task_status']['total']}")
            log_messages.append(f"Requirements: {curr_user_goal_state_score['requirements']['passed']}/{curr_user_goal_state_score['requirements']['total']}")
            log_messages.append(f"Preferences: {curr_user_goal_state_score['preferences']['passed']}/{curr_user_goal_state_score['preferences']['total']}")
            log_messages.append("\n\nVisualizer input: " + json.dumps(result))
            
            print("\n".join(log_messages), "\n\n\n")
            
            return curr_user_goal_state_score,result
        except Exception as e:
            print(f"An error occurred: {e}")
            print(traceback.format_exc())
            print(f"Retrying {retry+1} times")
    return None

def main(filepath, output_file):
    conversations = []

    with open(filepath, "r") as f:
        conversations = [json.loads(line.strip()) for line in f]
    conversations = sorted(conversations, key=lambda conversation: conversation["sample_id"])

    overall_user_goal_state_score = {
        "profile": {"passed": 0, "total": 0},
        "policy": {"passed": 0, "total": 0},
        "task_status": {"passed": 0, "total": 0},
        "requirements": {"passed": 0, "total": 0},
        "preferences": {"passed": 0, "total": 0},
        "total": {"passed": 0, "total": 0},
    }

    with open(output_file, "w") as out_file:
        batch_size = 60
        for i in range(0, len(conversations), batch_size):
            batch = list(enumerate(conversations))[i:i+batch_size]
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=20) as executor:
                results = list(executor.map(process_single_conversation, batch))

            for result_tuple in results:
                if result_tuple == None: continue

                curr_user_goal_state_score,result = result_tuple
                conversation_result = {"result": result, "scores": curr_user_goal_state_score}

                out_file.write(json.dumps(conversation_result) + "\n")
                out_file.flush()

                for category in ["profile", "policy", "task_status", "requirements", "preferences"]:
                    overall_user_goal_state_score[category]["passed"] += curr_user_goal_state_score[category]["passed"]
                    overall_user_goal_state_score[category]["total"] += curr_user_goal_state_score[category]["total"]
                
                overall_user_goal_state_score["total"]["passed"] += curr_user_goal_state_score["total"]["passed"]
                overall_user_goal_state_score["total"]["total"] += curr_user_goal_state_score["total"]["total"]
            
            print("\nOverall User Goal State Score:")
            print(json.dumps(overall_user_goal_state_score, indent=2))
            print(f"\nTotal: {overall_user_goal_state_score['total']['passed']}/{overall_user_goal_state_score['total']['total']}")
            print("\nDetailed Overall Score Breakdown:")
            print(f"Profile: {overall_user_goal_state_score['profile']['passed']}/{overall_user_goal_state_score['profile']['total']}")
            print(f"Policy: {overall_user_goal_state_score['policy']['passed']}/{overall_user_goal_state_score['policy']['total']}")
            print(f"Task Status: {overall_user_goal_state_score['task_status']['passed']}/{overall_user_goal_state_score['task_status']['total']}")
            print(f"Requirements: {overall_user_goal_state_score['requirements']['passed']}/{overall_user_goal_state_score['requirements']['total']}")
            print(f"Preferences: {overall_user_goal_state_score['preferences']['passed']}/{overall_user_goal_state_score['preferences']['total']}")
            print("\n\n")

        overall_user_goal_state_score["profile"]["percentage"] = (overall_user_goal_state_score["profile"]["passed"] / overall_user_goal_state_score["profile"]["total"] * 100) if overall_user_goal_state_score["profile"]["total"] > 0 else 0
        overall_user_goal_state_score["policy"]["percentage"] = (overall_user_goal_state_score["policy"]["passed"] / overall_user_goal_state_score["policy"]["total"] * 100) if overall_user_goal_state_score["policy"]["total"] > 0 else 0
        overall_user_goal_state_score["task_status"]["percentage"] = (overall_user_goal_state_score["task_status"]["passed"] / overall_user_goal_state_score["task_status"]["total"] * 100) if overall_user_goal_state_score["task_status"]["total"] > 0 else 0
        overall_user_goal_state_score["requirements"]["percentage"] = (overall_user_goal_state_score["requirements"]["passed"] / overall_user_goal_state_score["requirements"]["total"] * 100) if overall_user_goal_state_score["requirements"]["total"] > 0 else 0
        overall_user_goal_state_score["preferences"]["percentage"] = (overall_user_goal_state_score["preferences"]["passed"] / overall_user_goal_state_score["preferences"]["total"] * 100) if overall_user_goal_state_score["preferences"]["total"] > 0 else 0
        overall_user_goal_state_score["total"]["percentage"] = (overall_user_goal_state_score["total"]["passed"] / overall_user_goal_state_score["total"]["total"] * 100) if overall_user_goal_state_score["total"]["total"] > 0 else 0
        overall_user_goal_state_score["average_percentage"] = (overall_user_goal_state_score["profile"]["percentage"] + overall_user_goal_state_score["policy"]["percentage"] + overall_user_goal_state_score["task_status"]["percentage"] + overall_user_goal_state_score["requirements"]["percentage"] + overall_user_goal_state_score["preferences"]["percentage"]) / 5

        out_file.write("\n\n\n" + json.dumps({"Overal User Goal State Score": overall_user_goal_state_score}) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str)
    parser.add_argument("--output_file", type=str)
    args = parser.parse_args()

    main(args.file_path, args.output_file)
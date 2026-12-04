
import pandas as pd

# Create Dataset
data = [
    {
        "Example_ID": "E01",
        "Technique": "Zero-Shot",
        "Role": "customer service assistant",
        "Task": "Analyze the sentiment",
        "Input_Text": "The service was excellent and helpful",
        "Example_Input": "",
        "Example_Output": ""
    },
    {
        "Example_ID": "E02",
        "Technique": "One-Shot",
        "Role": "sentiment analyst",
        "Task": "Analyze the sentiment",
        "Input_Text": "The product quality is poor",
        "Example_Input": "Excellent service",
        "Example_Output": "Positive"
    },
    {
        "Example_ID": "E03",
        "Technique": "Few-Shot",
        "Role": "sentiment analyst",
        "Task": "Analyze the sentiment",
        "Input_Text": "The delivery was quick and helpful",
        "Example_Input": "",
        "Example_Output": ""
    },
    {
        "Example_ID": "E04",
        "Technique": "Role-Based",
        "Role": "project manager",
        "Task": "Suggest a professional rewrite",
        "Input_Text": "Please send the project file",
        "Example_Input": "",
        "Example_Output": ""
    }
]

df = pd.DataFrame(data)


# Sentiment Analysis
positive_words = {
    "quick", "perfectly", "excellent",
    "helpful", "love", "early", "great"
}

negative_words = {
    "poor", "dull", "stopped",
    "broken", "slow", "unavailable"
}


def sentiment_demo(sentence):
    words = set(
        sentence.lower().replace(".", "").replace(",", "").split()
    )

    score = len(words & positive_words) - len(words & negative_words)

    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"


# Construct Prompt
def construct_prompt(row):

    role = row["Role"]
    task = row["Task"]
    text = row["Input_Text"]
    technique = row["Technique"]

    if technique == "Zero-Shot":
        return f"You are a {role}. {task}: {text}"

    elif technique == "One-Shot":
        return (
            f"You are a {role}. {task}. Example: "
            f"{row['Example_Input']} -> {row['Example_Output']}. "
            f"New input: {text}"
        )

    elif technique == "Few-Shot":
        return (
            f"You are a {role}. {task}. Examples: "
            "Excellent service -> Positive; "
            "Poor quality -> Negative. "
            f"New input: {text}"
        )

    else:
        return f"Act as a {role}. {task}: {text}"


# Display Results
print("----- PROMPTING TECHNIQUES -----")

for _, row in df.iterrows():

    prompt = construct_prompt(row)

    if "sentiment" in row["Task"].lower():
        response = sentiment_demo(row["Input_Text"])

    elif "priority" in row["Task"].lower():
        response = (
            "High"
            if "unavailable" in row["Input_Text"].lower()
            else "Low"
        )

    else:
        response = (
            "Suggested rewrite: Please share the project "
            "file at your earliest convenience."
        )

    print("\nID:", row["Example_ID"])
    print("Technique:", row["Technique"])
    print("Constructed Prompt:", prompt)
    print("Python Demonstration Response:", response)


print("\nDemonstration completed successfully!")
print("Responses use predefined Python rules, not a live LLM.")

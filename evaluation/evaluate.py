import json
import requests
import time

API_URL = "http://localhost:8000/ask"
QUESTIONS_FILE = "evaluation/questions.json"
REPORT_FILE = "evaluation/report.md"

def evaluate():
    with open(QUESTIONS_FILE, "r") as f:
        questions = json.load(f)
    
    results = []
    
    print("Starting Evaluation...")
    with open(REPORT_FILE, "w") as report:
        report.write("# Evaluation Report\n\n")
        report.write("| Question | Answer | Citations | Type |\n")
        report.write("|---|---|---|---|\n")
        
        for idx, item in enumerate(questions):
            q = item["question"]
            q_type = item["type"]
            
            response = requests.post(API_URL, json={"question": q, "debug": False})
            if response.status_code == 200:
                data = response.json()
                ans = data["answer"].replace("\n", " ")
                cites = ", ".join(data["citations"])
                
                # Simple Hallucination Check
                is_hallucinated = "This information is not available" in ans
                
                results.append({
                    "q": q, 
                    "a": ans, 
                    "cites": cites, 
                    "type": q_type,
                    "grounded": not is_hallucinated
                })
                
                report.write(f"| {q} | {ans[:100]}... | {cites} | {q_type} |\n")
                print(f"Processed {idx+1}/{len(questions)}")
            else:
                print(f"Error on Q: {q}")

        # Metrics Calculation
        total = len(results)
        grounded_count = sum(1 for r in results if r["grounded"])
        
        report.write(f"\n## Metrics\n")
        report.write(f"- **Total Questions:** {total}\n")
        report.write(f"- **Hit Rate (Grounded Answers):** {grounded_count}/{total} ({(grounded_count/total)*100:.2f}%)\n")

if __name__ == "__main__":
    evaluate()
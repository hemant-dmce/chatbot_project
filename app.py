from flask import *
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("conv.csv", encoding="utf-8", engine="python")

app = Flask(__name__)

@app.route("/", methods=["POST", "GET"])
def home():

    chat = ""

    if request.method == "POST":

        old_chat = request.form["chat"]
        qts = request.form["qts"].strip().lower()

        texts = [qts] + data["question"].str.lower().tolist()

        cv = TfidfVectorizer(stop_words="english")
        vector = cv.fit_transform(texts)

        cs = cosine_similarity(vector)

        scores = cs[0][1:]
        data["score"] = scores * 100

        result = data.sort_values(by="score", ascending=False)
        result = result[result["score"] > 15]

        # ============================
        # RESPONSE LOGIC
        # ============================

        if len(result) == 0:

            # manual keyword override
            if "thank" in qts:
                msg = "🤖 KamalAI: Thank you! Visit again 😊"

            elif "date" in qts or "time" in qts or "timing" in qts:
                msg = "🤖 KamalAI: 23rd Feb to 20th March | Mon to Fri | 9pm to 11pm"

            else:
                msg = "🤖 KamalAI: Sorry, I couldn't understand that. Please contact 7498405040."

        else:
            ans = result.iloc[0]["answer"]
            msg = "🤖 KamalAI: " + ans

        new_chat = "🧑 You: " + qts + "\n" + msg
        chat = old_chat + "\n" + new_chat

        return render_template("home.html", msg=msg, chat=chat.strip())

    return render_template("home.html")


if __name__ == "__main__":
    # app.run()
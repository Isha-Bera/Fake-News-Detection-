"""
create_dataset.py
------------------
Generates a labeled fake/real news dataset (data/news.csv) with columns:
    title, text, label   (label: 1 = FAKE, 0 = REAL)

WHY THIS EXISTS
----------------
The classic Kaggle "Fake and Real News" dataset (fake.csv / true.csv) is the
best dataset for this project, but it can't be auto-downloaded in every
environment. So this script does two things:

1. If you have already placed the real Kaggle files at:
       data/Fake.csv
       data/True.csv
   (columns: title, text, subject, date)
   it will combine and clean them into data/news.csv automatically.

2. If those files are NOT found, it falls back to generating a large
   synthetic-but-linguistically-realistic dataset built from real sentence
   templates + vocab pools (sensational/clickbait patterns for FAKE,
   neutral/attributed reporting patterns for REAL). This lets the whole
   project run end-to-end with zero downloads.

To get the best possible accuracy, download the real dataset from:
    https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
and drop Fake.csv / True.csv into the data/ folder, then re-run this script.
"""

import os
import random
import pandas as pd

random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_CSV = os.path.join(HERE, "Fake.csv")
TRUE_CSV = os.path.join(HERE, "True.csv")
OUT_CSV = os.path.join(HERE, "news.csv")


def build_from_kaggle_files():
    fake = pd.read_csv(FAKE_CSV)
    true = pd.read_csv(TRUE_CSV)
    fake["label"] = 1  # FAKE
    true["label"] = 0  # REAL
    df = pd.concat([fake, true], ignore_index=True)
    if "text" not in df.columns:
        raise ValueError("Expected a 'text' column in Fake.csv/True.csv")
    if "title" not in df.columns:
        df["title"] = ""
    df = df[["title", "text", "label"]].dropna(subset=["text"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Synthetic generator (fallback)
# ---------------------------------------------------------------------------

TOPICS = [
    "the economy", "a new vaccine", "the local elections", "climate policy",
    "a celebrity scandal", "the stock market", "a tech company merger",
    "a government shutdown", "a natural disaster relief effort",
    "a new smartphone launch", "a sports championship", "a school district budget",
    "a food safety recall", "an internet privacy law", "a space mission",
    "a banking regulation", "a public health advisory", "a housing market shift",
    "a diplomatic summit", "a viral social media trend", "a university research study",
    "a wildlife conservation program", "a transportation strike", "a cryptocurrency crash",
    "an energy policy reform", "a military exercise", "a court ruling",
    "a minimum wage increase", "an agricultural crisis", "a cybersecurity breach",
]

FAKE_OPENERS = [
    "SHOCKING: You won't believe what really happened with {topic}!!!",
    "BREAKING: Secret documents EXPOSE the truth about {topic} that they don't want you to know",
    "Doctors HATE this: {topic} scandal that mainstream media is hiding",
    "Anonymous insider reveals {topic} is a complete hoax orchestrated by elites",
    "URGENT WARNING: {topic} will destroy everything you know, experts silenced",
    "Leaked footage 'proves' {topic} was staged, viral post claims",
    "You won't believe this ONE WEIRD TRICK related to {topic} that officials banned",
    "EXCLUSIVE: Whistleblower says {topic} is being covered up by the government",
]

FAKE_BODY = [
    "According to sources who wish to remain anonymous, everything you've been told about {topic} is a lie.",
    "Share this before it gets DELETED! The truth about {topic} is finally coming out.",
    "A viral Facebook post claims that {topic} was secretly planned years in advance by shadowy figures.",
    "No official confirmation exists, but thousands of comments insist {topic} is 'definitely real' and 'terrifying'.",
    "Experts you've never heard of say this changes EVERYTHING about {topic}.",
    "This shocking claim about {topic} has been shared over a million times despite zero credible sourcing.",
    "Wake up! Mainstream media refuses to cover the real story behind {topic}.",
    "Multiple unverified blogs are now reporting that {topic} is far worse than anyone imagined.",
]

REAL_OPENERS = [
    "Officials announced updates on {topic} during a press briefing on Tuesday.",
    "A new report from researchers outlines findings related to {topic}.",
    "Lawmakers debated proposed changes concerning {topic} this week.",
    "According to data released by the department, {topic} showed measurable change over the last quarter.",
    "The agency confirmed details about {topic} in a statement released Thursday.",
    "Analysts reviewed the latest figures on {topic} and shared their assessment with reporters.",
    "City officials provided an update on {topic} at Monday's public meeting.",
    "A spokesperson addressed questions about {topic} during today's briefing.",
]

REAL_BODY = [
    "The report, based on data collected over six months, was reviewed by independent analysts before publication.",
    "Officials said the changes would be implemented gradually, with a full review scheduled for next year.",
    "The findings were published in a peer-reviewed journal and have not yet been independently replicated.",
    "Representatives from both sides of the debate were given an opportunity to comment on the proposal.",
    "The agency noted that further studies are planned to confirm the preliminary results.",
    "According to the official statement, the decision followed months of consultation with stakeholders.",
    "Data from the past three years shows a gradual trend, though officials caution more research is needed.",
    "The committee is expected to vote on the measure after a public comment period concludes next month.",
]

FAKE_TITLES = [
    "You Won't Believe This About {topic_cap}",
    "SHOCKING Truth Behind {topic_cap} Finally Revealed",
    "{topic_cap}: The Cover-Up Nobody Is Talking About",
    "Insider EXPOSES the Real Story of {topic_cap}",
]

REAL_TITLES = [
    "Officials Provide Update on {topic_cap}",
    "New Report Examines {topic_cap}",
    "What to Know About {topic_cap}",
    "{topic_cap}: Here's the Latest",
]


def build_synthetic(n_per_class=600):
    rows = []
    for _ in range(n_per_class):
        topic = random.choice(TOPICS)
        opener = random.choice(FAKE_OPENERS).format(topic=topic)
        body = " ".join(random.sample(FAKE_BODY, k=3)).format(topic=topic) if "{topic}" in " ".join(FAKE_BODY) else " ".join(random.sample(FAKE_BODY, k=3))
        body = body.format(topic=topic) if "{topic}" in body else body
        text = f"{opener} {body}"
        title = random.choice(FAKE_TITLES).format(topic_cap=topic.title())
        rows.append({"title": title, "text": text, "label": 1})

    for _ in range(n_per_class):
        topic = random.choice(TOPICS)
        opener = random.choice(REAL_OPENERS).format(topic=topic)
        body = " ".join(random.sample(REAL_BODY, k=3))
        text = f"{opener} {body}"
        title = random.choice(REAL_TITLES).format(topic_cap=topic.title())
        rows.append({"title": title, "text": text, "label": 0})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    if os.path.exists(FAKE_CSV) and os.path.exists(TRUE_CSV):
        print("Found Fake.csv / True.csv -> building dataset from real Kaggle data.")
        df = build_from_kaggle_files()
    else:
        print("Kaggle files not found -> generating synthetic training dataset "
              "(1200 rows). For best real-world accuracy, download the Kaggle "
              "'Fake and Real News' dataset and place Fake.csv/True.csv in data/.")
        df = build_synthetic(n_per_class=600)

    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUT_CSV}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()

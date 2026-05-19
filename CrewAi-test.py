import os
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool

# =========================
# LOAD ENV
# =========================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

if not SERPER_API_KEY:
    raise ValueError("SERPER_API_KEY not found in .env")


# =========================
# LLM
# =========================

llm = LLM(
    model="groq/llama-3.1-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0.2
)


# =========================
# TOOLS
# =========================

search_tool = SerperDevTool()


# =========================
# READ CV
# =========================

try:
    with open("CV.txt", "r", encoding="utf-8") as file:
        cv_text = file.read()
except FileNotFoundError:
    raise FileNotFoundError("Файл CV.txt не знайдено")


# =========================
# AGENTS
# =========================

job_collector = Agent(
    role="Job Collector",
    goal="Знайти актуальні Junior/Trainee Python вакансії",
    backstory="""
    Ти досвідчений IT recruiter.
    Твоя задача — шукати актуальні вакансії для Junior Python Developer.
    """,
    verbose=True,
    llm=llm,
    tools=[search_tool]
)

cv_analyzer = Agent(
    role="CV Analyzer",
    goal="Проаналізувати резюме кандидата",
    backstory="""
    Ти професійний HR-аналітик.
    Ти вмієш знаходити сильні та слабкі сторони резюме.
    """,
    verbose=True,
    llm=llm
)

match_scorer = Agent(
    role="Match Scorer",
    goal="Оцінити відповідність кандидата вакансіям",
    backstory="""
    Ти senior HR consultant.
    Ти оцінюєш наскільки кандидат відповідає вимогам вакансій.
    """,
    verbose=True,
    llm=llm
)


# =========================
# TASKS
# =========================

task1 = Task(
    description="""
    Збери інформацію про 10 актуальних remote вакансій
    на позицію Junior/Trainee Python Developer.

    Для кожної вакансії вкажи:
    - title
    - company
    - salary
    - stack
    - requirements
    - seniority
    - link
    """,
    expected_output="""
    Список з 10 вакансій у структурованому форматі.
    """,
    agent=job_collector
)

task2 = Task(
    description=f"""
    Проаналізуй наступне резюме:

    {cv_text}

    Виділи:
    - tech stack
    - experience
    - pet projects
    - strengths
    - weaknesses
    - missing skills
    """,
    expected_output="""
    Детальний аналіз резюме кандидата.
    """,
    agent=cv_analyzer
)

task3 = Task(
    description="""
    На основі вакансій та аналізу резюме:

    1. Оціни наскільки кандидат підходить вакансіям
    2. Вкажи match percentage
    3. Вкажи яких навичок не вистачає
    4. Дай рекомендації що потрібно вивчити
    5. Зроби фінальний висновок
    """,
    expected_output="""
    Повний HR-висновок щодо відповідності кандидата вакансіям.
    """,
    agent=match_scorer
)


# =========================
# CREW
# =========================

crew = Crew(
    agents=[
        job_collector,
        cv_analyzer,
        match_scorer
    ],
    tasks=[
        task1,
        task2,
        task3
    ],
    process=Process.sequential,
    verbose=True
)


# =========================
# RUN
# =========================

print("\nStarting CrewAI...\n")

result = crew.kickoff()

print("\n================ RESULT ================\n")
print(result)
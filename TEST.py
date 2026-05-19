import os
from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv

load_dotenv()

my_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"]
)

researcher = Agent(
    role='Старший дослідник технологій',
    goal='Знайти 3 головні фішки Python 3.13 та 3.14',
    backstory="Ти провідний аналітик мов програмування.",
    verbose=True,
    llm=my_llm
)

writer = Agent(
    role='Технічний копірайтер',
    goal='Написати пост для Telegram про Python',
    backstory="Ти майстер коротких і цікавих постів.",
    verbose=True,
    llm=my_llm
)

task1 = Task(
    description="Проаналізуй оновлення Python 3.13-3.14 і виділи 3 фішки.",
    agent=researcher,
    expected_output="Список з 3-х ключових технологічних трендів."
)

task2 = Task(
    description="На основі дослідження напиши пост українською мовою з емодзі.",
    agent=writer,
    expected_output="Готовий текст посту."
)

tech_crew = Crew(
    agents=[researcher, writer],
    tasks=[task1, task2]
)

print("\n--- Запуск через Groq (Llama 3) ---")
result = tech_crew.kickoff()
print("\nРЕЗУЛЬТАТ:\n", result)
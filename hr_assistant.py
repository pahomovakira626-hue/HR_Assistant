# -*- coding: utf-8 -*-
"""
HR Assistant — AI-помощник для рекрутеров
Версия 2.0 | Создан: Кира Пахомова
Описание: Генерация вопросов, тестовых заданий и ОБЪЕКТИВНАЯ оценка кандидатов через LLM
"""

import json
import os
import re
import requests
from datetime import datetime

# ============================================
# КОНФИГУРАЦИЯ
# ============================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "deepseek-r1:8b"

RESULTS_DIR = "hr_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================
# БАЗОВЫЕ ФУНКЦИИ
# ============================================

def call_llm(prompt, temperature=0.3):
    """Отправляет запрос к Ollama и возвращает ответ"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "temperature": temperature,
                "options": {"num_predict": 2000}
            },
            timeout=90
        )
        
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        else:
            return f"❌ Ошибка: {response.status_code}"
            
    except Exception as e:
        return f"❌ Ошибка подключения к Ollama: {e}"


def parse_json_response(response):
    """Универсальный парсер JSON из ответа LLM"""
    if not response:
        return {"error": "Пустой ответ", "raw_response": ""}
    
    # 1. Пробуем найти JSON в markdown блоке
    json_block = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
    if json_block:
        try:
            return json.loads(json_block.group(1))
        except:
            pass
    
    # 2. Пробуем найти JSON объект
    json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            start = response.find('{')
            end = response.rfind('}')
            if start != -1 and end != -1:
                json_str = response[start:end+1]
                return json.loads(json_str)
        except:
            pass
    
    # 3. Если JSON не найден, возвращаем текст
    return {
        "error": "Не удалось распарсить JSON",
        "raw_response": response[:500] + "..." if len(response) > 500 else response
    }


# ============================================
# ОСНОВНЫЕ ФУНКЦИИ
# ============================================

def generate_interview_questions(vacancy_text, company_name=""):
    """Генерирует вопросы для собеседования"""
    
    if len(vacancy_text.strip()) < 50:
        vacancy_text = vacancy_text + """
        (Дополнительная информация: вакансия для IT-компании, 
        требуется опыт работы от 1 года, навыки коммуникации и работы в команде)
        """
    
    prompt = f"""
Ты — опытный HR-специалист и технический интервьюер.
На основе вакансии создай вопросы для собеседования.

### ВАКАНСИЯ:
{vacancy_text}

{f"### КОМПАНИЯ: {company_name}" if company_name else ""}

### ТВОЯ ЗАДАЧА:
Создай вопросы, разделенных на категории:

1. **ТЕХНИЧЕСКИЕ ВОПРОСЫ (3-5 шт.)** — проверка профессиональных навыков
2. **ПОВЕДЕНЧЕСКИЕ ВОПРОСЫ (3 шт.)** — проверка soft skills (метод STAR)
3. **КЕЙС-ВОПРОСЫ (2 шт.)** — проверка бизнес-мышления

### ФОРМАТ ОТВЕТА (ТОЛЬКО JSON, БЕЗ MARKDOWN):
{{
    "technical": [
        {{"question": "Вопрос 1", "expected_answer": "Краткий ожидаемый ответ"}},
        {{"question": "Вопрос 2", "expected_answer": "Краткий ожидаемый ответ"}}
    ],
    "behavioral": [
        {{"question": "Вопрос 1", "tip": "На что обратить внимание"}},
        {{"question": "Вопрос 2", "tip": "На что обратить внимание"}}
    ],
    "cases": [
        {{"scenario": "Описание кейса", "evaluation": "Что оценивать"}},
        {{"scenario": "Описание кейса", "evaluation": "Что оценивать"}}
    ]
}}
"""
    
    response = call_llm(prompt)
    return parse_json_response(response)


def generate_test_task(vacancy_text, position, level="Middle", time_limit="4 часа"):
    """Генерирует тестовое задание"""
    
    if len(vacancy_text.strip()) < 50:
        vacancy_text = vacancy_text + f"""
        (Дополнительная информация: позиция {position}, уровень {level}, 
        стек технологий: Python, SQL, Git)
        """
    
    prompt = f"""
Ты — технический лид в IT-компании.
Создай тестовое задание для кандидата на позицию {position}.

### ДОЛЖНОСТЬ: {position}
### УРОВЕНЬ: {level}
### ВРЕМЯ: {time_limit}
### ВАКАНСИЯ:
{vacancy_text}

### ТВОЯ ЗАДАЧА:
Создай реалистичное тестовое задание.

### ФОРМАТ ОТВЕТА (ТОЛЬКО JSON, БЕЗ MARKDOWN):
{{
    "title": "Название задания",
    "description": "Описание задачи",
    "requirements": ["Требование 1", "Требование 2", "Требование 3"],
    "deliverables": ["Что сдать", "В каком формате"],
    "evaluation_criteria": [
        {{"criterion": "Критерий 1", "weight": 30}},
        {{"criterion": "Критерий 2", "weight": 40}},
        {{"criterion": "Критерий 3", "weight": 30}}
    ],
    "time_limit": "{time_limit}"
}}
"""
    
    response = call_llm(prompt)
    return parse_json_response(response)


def evaluate_candidate(vacancy_text, candidate_answer, position):
    """
    УЛУЧШЕННАЯ ВЕРСИЯ: Объективная оценка ответа кандидата
    """
    
    prompt = f"""
Ты — эксперт по оценке кандидатов с 10-летним опытом в найме.
Проанализируй ответ кандидата и дай объективную оценку.

### ВАКАНСИЯ: {position}
{vacancy_text[:500]}

### ОТВЕТ КАНДИДАТА:
{candidate_answer[:3000]}

### КРИТЕРИИ ОЦЕНКИ (0-100):

1. **ТЕХНИЧЕСКАЯ ПРАВИЛЬНОСТЬ (technical_score):**
   - Знание методологий и инструментов
   - Правильность терминологии
   - Понимание процессов

2. **ПОЛНОТА ОТВЕТА (completeness_score):**
   - Есть ли конкретные примеры?
   - Есть ли измеримые результаты (цифры, проценты)?
   - Раскрыты ли все аспекты вопроса?

3. **СТРУКТУРИРОВАННОСТЬ (structure_score):**
   - Логичность изложения
   - Использование STAR/методик
   - Четкость и ясность

4. **ПРАКТИЧЕСКАЯ ПРИМЕНИМОСТЬ (practicality_score):**
   - Реалистичность примеров
   - Применимость знаний на практике
   - Уровень экспертизы

### ВАЖНО! ИЩИ В ОТВЕТАХ:
- Цифры и проценты (15%, 18%, в 2 раза, +20%)
- Конкретные методологии (MEDDIC, SPIN, STAR, 80/20)
- Реальные кейсы с измеримыми результатами
- Понимание бизнес-процессов и кросс-функционального взаимодействия
- Конкретные инструменты (Salesforce, HubSpot)

### ФОРМАТ ОТВЕТА (ТОЛЬКО JSON, БЕЗ MARKDOWN):
{{
    "technical_score": 85,
    "completeness_score": 90,
    "structure_score": 95,
    "practicality_score": 88,
    "overall_score": 89,
    "strengths": [
        "Сильная сторона 1 с конкретным примером из ответа",
        "Сильная сторона 2 с конкретным примером из ответа",
        "Сильная сторона 3 с конкретным примером из ответа"
    ],
    "weaknesses": [
        "Слабость 1 с объяснением, что можно улучшить",
        "Слабость 2 с объяснением, что можно улучшить"
    ],
    "recommendation": "Рекомендация: пригласить на следующий этап / уточнить детали",
    "detailed_feedback": "Подробная обратная связь с конкретными цитатами из ответа"
}}
"""
    
    response = call_llm(prompt)
    return parse_json_response(response)


def generate_job_description(role, company, skills, requirements):
    """Генерирует текст вакансии"""
    
    prompt = f"""
Ты — HR-специалист. Создай текст вакансии для публикации.

### ДОЛЖНОСТЬ: {role}
### КОМПАНИЯ: {company}
### НАВЫКИ: {', '.join(skills) if skills else 'Не указаны'}
### ТРЕБОВАНИЯ: {', '.join(requirements) if requirements else 'Не указаны'}

Создай профессиональное описание вакансии с разделами:
- Краткое описание
- Обязанности
- Требования
- Условия работы
- Как откликнуться

ОТВЕЧАЙ ОБЫЧНЫМ ТЕКСТОМ, БЕЗ JSON.
"""
    
    return call_llm(prompt)


# ============================================
# ФУНКЦИИ ДЛЯ КРАСИВОГО ВЫВОДА
# ============================================

def save_result(data, filename):
    """Сохраняет результат в JSON файл"""
    filepath = os.path.join(RESULTS_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Сохранено: {filepath}")
    return filepath


def print_formatted_questions(questions):
    """Красиво выводит вопросы для собеседования"""
    
    print("\n" + "="*60)
    print("📋 ВОПРОСЫ ДЛЯ СОБЕСЕДОВАНИЯ")
    print("="*60)
    
    if isinstance(questions, dict) and "error" in questions:
        print(f"\n❌ {questions.get('error', 'Неизвестная ошибка')}")
        print(f"\n📝 Сырой ответ модели:\n{questions.get('raw_response', '')}")
        return
    
    if isinstance(questions, dict):
        tech = questions.get("technical", [])
        if tech:
            print("\n💻 ТЕХНИЧЕСКИЕ ВОПРОСЫ:")
            for i, q in enumerate(tech, 1):
                print(f"\n   {i}. {q.get('question', 'Вопрос не указан')}")
                if q.get('expected_answer'):
                    print(f"      📌 Ожидаемый ответ: {q.get('expected_answer', '')[:150]}...")
        else:
            print("\n💻 ТЕХНИЧЕСКИЕ ВОПРОСЫ: не найдены")
        
        behav = questions.get("behavioral", [])
        if behav:
            print("\n🧠 ПОВЕДЕНЧЕСКИЕ ВОПРОСЫ (STAR):")
            for i, q in enumerate(behav, 1):
                print(f"\n   {i}. {q.get('question', 'Вопрос не указан')}")
                if q.get('tip'):
                    print(f"      💡 Обратить внимание: {q.get('tip', '')}")
        else:
            print("\n🧠 ПОВЕДЕНЧЕСКИЕ ВОПРОСЫ: не найдены")
        
        cases = questions.get("cases", [])
        if cases:
            print("\n🎯 КЕЙС-ВОПРОСЫ:")
            for i, q in enumerate(cases, 1):
                print(f"\n   {i}. {q.get('scenario', 'Сценарий не указан')}")
                if q.get('evaluation'):
                    print(f"      📊 Оценивать: {q.get('evaluation', '')}")
        else:
            print("\n🎯 КЕЙС-ВОПРОСЫ: не найдены")
        
        if not tech and not behav and not cases:
            print("\n📝 Полный ответ модели:")
            print(json.dumps(questions, ensure_ascii=False, indent=2))
    else:
        print(f"\n❌ Неожиданный формат ответа: {type(questions)}")


def print_test_task(task):
    """Красиво выводит тестовое задание"""
    
    print("\n" + "="*60)
    print("📝 ТЕСТОВОЕ ЗАДАНИЕ")
    print("="*60)
    
    if isinstance(task, dict) and "error" in task:
        print(f"\n❌ {task.get('error', 'Неизвестная ошибка')}")
        print(f"\n📝 Сырой ответ модели:\n{task.get('raw_response', '')}")
        return
    
    if isinstance(task, dict):
        title = task.get('title', 'Без названия')
        print(f"\n📌 Название: {title}")
        
        description = task.get('description', '')
        if description:
            print(f"\n📋 Описание:\n{description}")
        
        requirements = task.get("requirements", [])
        if requirements:
            print(f"\n📋 Требования:")
            for req in requirements:
                print(f"   • {req}")
        
        deliverables = task.get("deliverables", [])
        if deliverables:
            print(f"\n📤 Что сдать:")
            for d in deliverables:
                print(f"   • {d}")
        
        time_limit = task.get('time_limit', 'Не указано')
        print(f"\n⏱️ Время: {time_limit}")
        
        criteria = task.get("evaluation_criteria", [])
        if criteria:
            print(f"\n📊 Критерии оценки:")
            for crit in criteria:
                weight = crit.get('weight', 0)
                criterion = crit.get('criterion', '')
                print(f"   • {criterion} — {weight}%")
    else:
        print(f"\n❌ Неожиданный формат ответа: {type(task)}")


def print_evaluation(evaluation):
    """
    УЛУЧШЕННАЯ ВЕРСИЯ: Красивый вывод оценки кандидата
    """
    
    print("\n" + "="*60)
    print("📊 ОЦЕНКА КАНДИДАТА")
    print("="*60)
    
    if isinstance(evaluation, dict) and "error" in evaluation:
        print(f"\n❌ {evaluation.get('error', 'Неизвестная ошибка')}")
        print(f"\n📝 Сырой ответ модели:\n{evaluation.get('raw_response', '')}")
        return
    
    if isinstance(evaluation, dict):
        overall = evaluation.get('overall_score', 0)
        
        # Определяем уровень кандидата
        if overall >= 85:
            level = "🏆 ВЫСОКИЙ УРОВЕНЬ (Senior/Lead)"
            emoji = "🌟"
        elif overall >= 70:
            level = "📈 ХОРОШИЙ УРОВЕНЬ (Middle+)"
            emoji = "⭐"
        elif overall >= 55:
            level = "📊 СРЕДНИЙ УРОВЕНЬ (Middle)"
            emoji = "💡"
        else:
            level = "📉 ТРЕБУЕТСЯ РАЗВИТИЕ (Junior)"
            emoji = "📚"
        
        print(f"\n{emoji} {level}")
        print(f"\n📈 Общая оценка: {overall}/100")
        print("-"*40)
        print(f"   💻 Техническая правильность: {evaluation.get('technical_score', 0)}/100")
        print(f"   📚 Полнота ответа: {evaluation.get('completeness_score', 0)}/100")
        print(f"   🏗️ Структурированность: {evaluation.get('structure_score', 0)}/100")
        print(f"   🔧 Практическая применимость: {evaluation.get('practicality_score', 0)}/100")
        
        strengths = evaluation.get("strengths", [])
        if strengths:
            print(f"\n✅ СИЛЬНЫЕ СТОРОНЫ:")
            for s in strengths:
                print(f"   • {s}")
        
        weaknesses = evaluation.get("weaknesses", [])
        if weaknesses:
            print(f"\n⚠️ ЗОНЫ РОСТА:")
            for w in weaknesses:
                print(f"   • {w}")
        
        recommendation = evaluation.get('recommendation', '')
        if recommendation:
            print(f"\n🎯 РЕКОМЕНДАЦИЯ: {recommendation}")
        
        feedback = evaluation.get('detailed_feedback', '')
        if feedback:
            print(f"\n📝 ОБРАТНАЯ СВЯЗЬ:\n{feedback}")
        
        # Добавляем краткий итог
        print("\n" + "-"*40)
        if overall >= 70:
            print("✅ Кандидат демонстрирует хороший уровень. Рекомендуется к рассмотрению.")
        elif overall >= 55:
            print("💡 Кандидат имеет потенциал. Рекомендуется уточнить детали.")
        else:
            print("📚 Кандидату требуется дополнительное развитие. Рекомендуется запросить уточнения.")
            
    else:
        print(f"\n❌ Неожиданный формат ответа: {type(evaluation)}")


# ============================================
# ИНТЕРАКТИВНЫЙ РЕЖИМ
# ============================================

def interactive_mode():
    """Интерактивный режим для работы с HR Assistant"""
    
    print("="*60)
    print("🤖 HR ASSISTANT — AI-помощник для рекрутеров")
    print("   Версия 2.0 | Создан: Кира Пахомова")
    print("   Обновлено: улучшенная оценка кандидатов")
    print("="*60)
    print("\n💡 Подсказка: Для вакансии можно указать:")
    print("   • Текст вручную")
    print("   • Путь к файлу с текстом")
    print("   • Название должности (будет дополнено контекстом)")
    
    while True:
        print("\n" + "="*60)
        print("МЕНЮ:")
        print("  1. 📋 Сгенерировать вопросы для собеседования")
        print("  2. 📝 Сгенерировать тестовое задание")
        print("  3. 📊 Оценить ответ кандидата (УЛУЧШЕНО!)")
        print("  4. 📄 Сгенерировать текст вакансии")
        print("  5. 💾 Показать сохраненные результаты")
        print("  6. 🚪 Выход")
        print("="*60)
        
        choice = input("\nВыберите действие (1-6): ").strip()
        
        if choice == "1":
            print("\n📋 ГЕНЕРАЦИЯ ВОПРОСОВ ДЛЯ СОБЕСЕДОВАНИЯ")
            vacancy_text = input("Введите текст вакансии (или название должности): ").strip()
            
            if os.path.exists(vacancy_text):
                with open(vacancy_text, 'r', encoding='utf-8') as f:
                    vacancy_text = f.read()
                print(f"📄 Загружено из файла ({len(vacancy_text)} символов)")
            
            if not vacancy_text:
                print("❌ Текст вакансии не может быть пустым!")
                continue
            
            company = input("Название компании (опционально, Enter для пропуска): ").strip()
            
            print("\n⏳ Генерация вопросов (до 30 секунд)...")
            questions = generate_interview_questions(vacancy_text, company)
            
            print_formatted_questions(questions)
            
            save_choice = input("\nСохранить результат? (y/n): ").strip().lower()
            if save_choice == 'y':
                filename = f"questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                save_result(questions, filename)
        
        elif choice == "2":
            print("\n📝 ГЕНЕРАЦИЯ ТЕСТОВОГО ЗАДАНИЯ")
            vacancy_text = input("Введите текст вакансии (или название должности): ").strip()
            
            if os.path.exists(vacancy_text):
                with open(vacancy_text, 'r', encoding='utf-8') as f:
                    vacancy_text = f.read()
                print(f"📄 Загружено из файла ({len(vacancy_text)} символов)")
            
            if not vacancy_text:
                print("❌ Текст вакансии не может быть пустым!")
                continue
            
            position = input("Должность: ").strip() or "Разработчик"
            level = input("Уровень (Junior/Middle/Senior), Enter для Middle: ").strip() or "Middle"
            time_limit = input("Ограничение по времени, Enter для '4 часа': ").strip() or "4 часа"
            
            print("\n⏳ Генерация тестового задания (до 30 секунд)...")
            task = generate_test_task(vacancy_text, position, level, time_limit)
            
            print_test_task(task)
            
            save_choice = input("\nСохранить результат? (y/n): ").strip().lower()
            if save_choice == 'y':
                filename = f"test_task_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                save_result(task, filename)
        
        elif choice == "3":
            print("\n📊 ОЦЕНКА КАНДИДАТА (УЛУЧШЕННАЯ)")
            print("   Критерии: техническая правильность, полнота, структура, практика")
            print("   Ищет: цифры, методологии, конкретные примеры")
            
            vacancy_text = input("\nВведите текст вакансии: ").strip()
            
            if os.path.exists(vacancy_text):
                with open(vacancy_text, 'r', encoding='utf-8') as f:
                    vacancy_text = f.read()
                print(f"📄 Загружено из файла ({len(vacancy_text)} символов)")
            
            if not vacancy_text:
                print("❌ Текст вакансии не может быть пустым!")
                continue
            
            candidate_answer = input("\nВведите ответ кандидата (или путь к файлу): ").strip()
            
            if os.path.exists(candidate_answer):
                with open(candidate_answer, 'r', encoding='utf-8') as f:
                    candidate_answer = f.read()
                print(f"📄 Загружено из файла ({len(candidate_answer)} символов)")
            
            if not candidate_answer:
                print("❌ Ответ кандидата не может быть пустым!")
                continue
            
            position = input("\nДолжность: ").strip() or "Не указана"
            
            print("\n⏳ Оценка ответа (до 30 секунд)...")
            evaluation = evaluate_candidate(vacancy_text, candidate_answer, position)
            
            print_evaluation(evaluation)
            
            save_choice = input("\nСохранить результат? (y/n): ").strip().lower()
            if save_choice == 'y':
                filename = f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                save_result(evaluation, filename)
        
        elif choice == "4":
            print("\n📄 ГЕНЕРАЦИЯ ТЕКСТА ВАКАНСИИ")
            role = input("Должность: ").strip()
            company = input("Компания: ").strip()
            
            skills_input = input("Навыки (через запятую, Enter для пропуска): ").strip()
            skills = [s.strip() for s in skills_input.split(',')] if skills_input else []
            
            req_input = input("Требования (через запятую, Enter для пропуска): ").strip()
            requirements = [r.strip() for r in req_input.split(',')] if req_input else []
            
            if not role or not company:
                print("❌ Должность и компания обязательны!")
                continue
            
            print("\n⏳ Генерация текста вакансии (до 30 секунд)...")
            result = generate_job_description(role, company, skills, requirements)
            
            print("\n" + "="*60)
            print("📄 ТЕКСТ ВАКАНСИИ")
            print("="*60)
            print(result)
            
            save_choice = input("\nСохранить результат? (y/n): ").strip().lower()
            if save_choice == 'y':
                filename = f"job_description_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                with open(os.path.join(RESULTS_DIR, filename), 'w', encoding='utf-8') as f:
                    f.write(result)
                print(f"✅ Сохранено: {RESULTS_DIR}/{filename}")
        
        elif choice == "5":
            print("\n💾 СОХРАНЕННЫЕ РЕЗУЛЬТАТЫ")
            if os.path.exists(RESULTS_DIR):
                files = os.listdir(RESULTS_DIR)
                if files:
                    print(f"\n   📁 Папка: {RESULTS_DIR}")
                    print("   " + "-"*40)
                    for f in sorted(files):
                        size = os.path.getsize(os.path.join(RESULTS_DIR, f))
                        size_kb = size // 1024
                        print(f"   • {f} ({size_kb} КБ)")
                else:
                    print("   📭 Нет сохраненных результатов")
            else:
                print("   📭 Нет сохраненных результатов")
        
        elif choice == "6":
            print("\n👋 До свидания! Удачи в поиске работы!")
            break
        
        else:
            print("❌ Неверный выбор. Попробуйте снова.")


# ============================================
# ЗАПУСК
# ============================================

if __name__ == "__main__":
    interactive_mode()
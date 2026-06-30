from transformers import pipeline
import warnings

warnings.filterwarnings("ignore")
print("Запускаем нейросеть")

generator=pipeline("text-generation",model="ai-forever/rugpt3small_based_on_gpt2")
print("Введи начало истории...\n")
print("Для выхода напиши\n")
while True:
    user_input=input("Твое начало:")
    if user_input.lower()=='выход':
        break
    print("ИИ думает...")
    result=generator(user_input,max_Length=150,num_return_sequences=1,truncation=True,do_sample=True,temperature=0.8,repetition_penalty=1.2)
generated_text=result[0]['generated_text']
print("Результат: \n")
print(generated_text)
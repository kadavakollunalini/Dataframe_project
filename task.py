import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)

import pandas as pd

# 100 School Information Assistant Questions and Answers
data = [
    ["What is the school name?", "The school name is ABC Public School."],
    ["Where is the school located?", "The school is located in Hyderabad, Telangana."],
    ["What curriculum does the school follow?", "The school follows the CBSE curriculum."],
    ["What classes are offered?", "Classes from Nursery to Grade 12 are offered."],
    ["What are the school timings?", "The school timings are 8:30 AM to 3:30 PM."],
    ["When do admissions begin?", "Admissions usually begin in January."],
    ["What is the admission process?", "Fill out the admission form, submit the required documents, and attend an interaction."],
    ["What documents are required for admission?", "Birth certificate, Aadhaar card, transfer certificate (if applicable), and passport-size photographs."],
    ["Is there an admission test?", "Yes, admission tests are conducted for selected grades."],
    ["How can I apply for admission?", "You can apply online or visit the school admission office."],
    ["What is the admission fee?", "Admission fees vary depending on the grade."],
    ["What is the annual tuition fee?", "Please contact the school office for the latest fee structure."],
    ["Are scholarships available?", "Yes, merit-based scholarships are available."],
    ["Is fee payment available online?", "Yes, online fee payment is available."],
    ["What payment methods are accepted?", "UPI, debit cards, credit cards, and net banking."],
    ["Does the school provide transportation?", "Yes, school bus services are available."],
    ["Which areas are covered by the buses?", "School buses cover major areas across the city."],
    ["How can I apply for bus transportation?", "Submit the transportation request form at the office."],
    ["Does the school provide hostel facilities?", "No, hostel facilities are not available."],
    ["Is there a school canteen?", "Yes, hygienic meals and snacks are available."],
    ["Does the school have a library?", "Yes, the school has a well-stocked library."],
    ["Is there a computer lab?", "Yes, a modern computer lab is available."],
    ["Are science laboratories available?", "Yes, Physics, Chemistry, and Biology labs are available."],
    ["Are smart classrooms available?", "Yes, all classrooms are equipped with smart boards."],
    ["Is Wi-Fi available on campus?", "Yes, secure Wi-Fi is available."],
    ["Does the school have sports facilities?", "Yes, indoor and outdoor sports facilities are available."],
    ["Which sports are offered?", "Cricket, football, basketball, volleyball, badminton, and athletics."],
    ["Does the school have a playground?", "Yes, there is a large playground."],
    ["Are extracurricular activities available?", "Yes, music, dance, drama, art, and clubs are available."],
    ["Does the school offer robotics classes?", "Yes, robotics classes are offered."],
    ["Are coding classes available?", "Yes, coding is introduced from middle school."],
    ["Does the school prepare students for Olympiads?", "Yes, Olympiad coaching is provided."],
    ["Does the school organize educational trips?", "Yes, educational tours are organized every year."],
    ["Are annual day celebrations conducted?", "Yes, annual day is celebrated every academic year."],
    ["Are cultural festivals celebrated?", "Yes, major national and cultural festivals are celebrated."],
    ["Are parent-teacher meetings held?", "Yes, PTMs are conducted every term."],
    ["How can parents monitor student progress?", "Through the parent portal and report cards."],
    ["Is a mobile app available?", "Yes, the school mobile app is available."],
    ["Is there an ERP portal?", "Yes, students and parents can access the ERP portal."],
    ["Can homework be viewed online?", "Yes, homework is available on the student portal."],
    ["Are online classes available?", "Yes, online classes are conducted when required."],
    ["What is the medium of instruction?", "English is the primary medium of instruction."],
    ["Is Hindi taught?", "Yes, Hindi is a compulsory subject."],
    ["Is Telugu taught?", "Yes, Telugu is offered as a language subject."],
    ["Is French available?", "Yes, French is offered as an optional language."],
    ["What is the student-teacher ratio?", "The student-teacher ratio is approximately 25:1."],
    ["Are teachers qualified?", "Yes, all teachers are highly qualified and experienced."],
    ["Is counseling available?", "Yes, student counseling services are available."],
    ["Is medical assistance available?", "Yes, first aid and medical support are available."],
    ["Are CCTV cameras installed?", "Yes, the campus is monitored with CCTV cameras."],
    ["Is campus security available?", "Yes, trained security personnel are available."],
    ["Are uniforms compulsory?", "Yes, school uniforms are mandatory."],
    ["Where can uniforms be purchased?", "Uniforms can be purchased from the authorized vendor."],
    ["Are textbooks available at school?", "Yes, textbooks are available at the school bookstore."],
    ["When does the academic year start?", "The academic year starts in June."],
    ["When are final exams conducted?", "Final examinations are usually conducted in March."],
    ["How are report cards issued?", "Report cards are issued after each term."],
    ["What is the attendance requirement?", "Students should maintain at least 75% attendance."],
    ["Can students bring mobile phones?", "No, mobile phones are generally not allowed."],
    ["Are ID cards mandatory?", "Yes, students must wear ID cards at all times."],
    ["Is there a lost and found section?", "Yes, the administration office manages lost and found items."],
    ["Can students borrow library books?", "Yes, students can borrow books according to library rules."],
    ["How can I request a Transfer Certificate?", "Submit a written application to the administration office."],
    ["How can I obtain a Bonafide Certificate?", "Apply through the school administration office."],
    ["How do I report student absence?", "Inform the class teacher or school office."],
    ["Is a leave application required?", "Yes, written leave applications are required."],
    ["How can I update student details?", "Submit the required documents to the administration office."],
    ["Does the school have an anti-bullying policy?", "Yes, the school has a strict anti-bullying policy."],
    ["How can I contact the principal?", "Appointments can be scheduled through the school office."],
    ["What are the office timings?", "The office is open from 9:00 AM to 4:00 PM."],
    ["What is the school contact number?", "+91-9876543210"],
    ["What is the school email address?", "info@abcschool.edu.in"],
    ["Does the school have a website?", "Yes, visit www.abcschool.edu.in."],
    ["Does the school offer kindergarten?", "Yes, Nursery, LKG, and UKG classes are available."],
    ["Is daycare available?", "No, daycare facilities are not available."],
    ["Are GPS-enabled buses available?", "Yes, all school buses have GPS tracking."],
    ["Do parents receive SMS alerts?", "Yes, SMS notifications are sent regularly."],
    ["Does the school conduct talent exams?", "Yes, talent assessments are organized."],
    ["Are career guidance sessions available?", "Yes, career guidance is provided for senior students."],
    ["Is spoken English training available?", "Yes, spoken English sessions are conducted."],
    ["Are personality development programs available?", "Yes, personality development workshops are organized."],
    ["Does the school have NCC?", "Yes, NCC is available for eligible students."],
    ["Are Scouts and Guides available?", "Yes, students can participate in Scouts and Guides."],
    ["Does the school have a music room?", "Yes, there is a dedicated music room."],
    ["Does the school have an art room?", "Yes, the school has a well-equipped art room."],
    ["Are dance classes available?", "Yes, dance classes are conducted."],
    ["Does the school issue participation certificates?", "Yes, certificates are issued for events and competitions."],
    ["Does the school have an alumni association?", "Yes, the school has an active alumni association."],
    ["Can parents meet teachers anytime?", "Meetings should be scheduled in advance."],
    ["Does the school provide special education support?", "Yes, support services are available."],
    ["Does the school encourage inclusive education?", "Yes, inclusive education is promoted."],
    ["How can I provide feedback?", "Feedback can be submitted through the school office or website."],
    ["How do I contact customer support?", "Contact the administration office during working hours."],
    ["Why should I choose this school?", "The school provides quality education, modern facilities, and holistic development."],
    ["Does the school have a swimming pool?", "No, the school does not have a swimming pool."],
    ["Does the school provide laptops?", "No, students are expected to bring their own devices if required."],
    ["Are weekend classes conducted?", "Weekend classes are conducted only for special programs."],
    ["Is summer camp organized?", "Yes, summer camps are organized every year."],
    ["Does the school conduct science exhibitions?", "Yes, annual science exhibitions are organized."],
    ["Are environmental awareness programs conducted?", "Yes, students participate in eco-friendly initiatives."],
    ["How can students join clubs?", "Students can register through the activity coordinator."],
]

# Create DataFrame
df = pd.DataFrame(data, columns=["Question", "Answer"])

# Display first few rows
print(df)
from datasets import load_dataset
df.to_json("train_data.json",orient="records",indent=4)
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
    return {
        "text": f"### Question: {data['Question']}\nAnswer: {data['Answer']}"
    }

dataset = dataset["train"].map(formatting)
print(dataset)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
def tokenize(prompt):
  result = tokenizer(prompt["text"],padding="max_length",truncation=True,max_length=128)
  result["labels"] = result["input_ids"].copy()
  return result
dataset = dataset.map(tokenize)
print(dataset)
from peft import (LoraConfig,get_peft_model)
config=LoraConfig(r=8,lora_alpha=16,
                   target_modules=["q_proj","v_proj"],
                  lora_dropout=0.1,bias="none",task_type="CAUSAL_LM")
model=get_peft_model(model,config)
model.print_trainable_parameters()
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False
)
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)
trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()
model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")
device = next(model.parameters()).device
prompt="""### Question:
When do admissions begin?
### Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device) for k,v in inputs.items()}
with torch.no_grad():
  output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))
import requests


# --- 1. מחלקת הנתונים שלנו (הבדיחה) ---
class Joke:
    def __init__(self, setup, punchline):
        self.setup = setup
        self.punchline = punchline



    def tell(self):
        print(f"{self.setup}  {self.punchline}")
        # כתוב פה את פקודות ההדפסה של הבדיח


# --- 2. מנהל התקשורת שלנו (שכבר בנינו) ---
class ApiManager:
    def __init__(self, url):
        self.api_url = url

    def fetch_data(self):
        response = requests.get(self.api_url)
        data = response.json()

        # שינוי קטן: במקום print אנחנו מחזירים את המילון החוצה!
        return data

    # --- Main ---


# יוצרים את המנהל
jokester = ApiManager("https://official-joke-api.appspot.com/random_joke")

# מפעילים את המנהל ושומרים את המילון שחזר בתוך משתנה
raw_data = jokester.fetch_data()

# 1. חלץ את ה-setup מתוך raw_data
s = raw_data["setup"]

# 2. חלץ את ה-punchline מתוך raw_data
p = raw_data["punchline"]

# 3. צור אובייקט מסוג Joke
my_joke = Joke(s,p)

# 4. בקש מהאובייקט לספר את הבדיחה
my_joke.tell()







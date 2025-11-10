import mysql.connector

def create_connection():
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",       # غيره إذا عندك مستخدم آخر
            password="",       # ضع كلمة المرور إذا حطيتها في XAMPP
            database="NeuroCam"
        )
        print("✅ تم الاتصال بقاعدة البيانات بنجاح!")
        return conn
    except mysql.connector.Error as err:
        print(f"❌ خطأ في الاتصال: {err}")
        return None

if __name__ == "__main__":
    connection = create_connection()
    if connection:
        connection.close()

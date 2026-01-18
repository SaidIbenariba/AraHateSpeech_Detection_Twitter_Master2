import time
from flask import Flask, render_template, request, flash
from functions import MultiModelPredictor

app = Flask(__name__)
app.secret_key = "arabic_hate_speech_secret_key" # ضروري لإظهار رسائل التنبيه

# تحميل النماذج مرة واحدة فقط عند بدء التشغيل
# ملاحظة: قد يستغرق هذا دقيقة في البداية بسبب أحجام النماذج
try:
    predictor = MultiModelPredictor()
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load models: {e}")
    predictor = None

@app.route("/", methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        tweet = request.form.get('tweet', '').strip()
        
        if not tweet:
            return render_template('index.html')

        if predictor is None:
            return "Error: Models failed to load. Check server logs.", 500

        try:
            # حساب وقت البداية للبحث العلمي
            start_time = time.time()
            
            # تنفيذ التنبؤ باستخدام الـ Ensemble والـ 4 نماذج
            results = predictor.predict_all(tweet)
            
            # حساب الوقت المستغرق
            execution_time = round(time.time() - start_time, 3)
            results['execution_time'] = execution_time

            return render_template("index.html", 
                                   results=results, 
                                   original_text=tweet)
                                   
        except Exception as e:
            print(f"Prediction Error: {e}")
            # في حال حدث خطأ، نعود للصفحة مع رسالة تنبيه
            return render_template('index.html', error="حدث خطأ أثناء تحليل النص. يرجى المحاولة مرة أخرى.")
    
    # طلب GET عادي (عند فتح الصفحة لأول مرة)f
    return render_template('index.html')

if __name__ == "__main__":
    # استخدام threaded=False مع TensorFlow/Keras أحياناً يكون أكثر استقراراً
    # ولكن مع Flask 3.0+ الوضع الافتراضي جيد
    app.run(debug=False, port=5000)

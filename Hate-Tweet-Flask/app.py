from flask import Flask, render_template, request, jsonify
from  functions import * 

app = Flask(__name__)


# @app.route("/", methods=["POST"])
# def display():
#     if request.form['tweet']: 
#         tweet = request.form['tweet']
#         tweet_str = str(tweet) 
#         cleaned_tweet, pred = prediction(tweet)
#         render_template("index.html", prediction = pred, text = tweet_str, cleaned_text=cleaned_tweet)

#     return jsonify(pred)

@app.route("/", methods=['GET']) 
def make_prediction():
    if(request.args): 
        pred = prediction(request.args['tweet'])
        return render_template("index.html", prediction = pred['label'], text = request.args['tweet'] , cleaned_text= pred['preprocessed_text'])
    else: 
        return render_template('index.html', prediction=" ", text=" ", cleaned_text=" " )


if __name__ == "__main__":
    app.run(debug=True)

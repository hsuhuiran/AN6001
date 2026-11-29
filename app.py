from flask import Flask,render_template,request
import joblib

dbsModel = joblib.load("DBS_SGD_model.pkl")
app = Flask(__name__)

@app.route("/",methods=["GET","POST"])
def index():
    return(render_template("index.html"))

@app.route("/main", methods=["GET", "POST"])
def main():
    return render_template("main.html")

@app.route("/dbs", methods=["GET", "POST"])
def dbs():
    return render_template("dbs.html")

@app.route("/dbsP", methods=["GET", "POST"])
def dbsP():
    q = float(request.form.get("q"))
    r = dbsModel.predict([[q]])
    return render_template("dbsP.html", r=r)

@app.route("/prediction",methods=["GET","POST"])
def prediction():
    q = float(request.form.get("q"))
    model = joblib.load('dbs.jl')
    pred = model.predict([[q]])
    r = pred[0][0]
    return(render_template("prediction.html", r=r[0][0]))

if __name__ == "__main__":
    app.run()


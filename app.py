from flask import Flask, render_template, redirect, url_for
import subprocess

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start', methods=['POST'])
def start_camera():
    # This runs final.py when the user clicks the Start Camera button
    subprocess.run(["python", "final.py"])
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)

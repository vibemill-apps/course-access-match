import os
import sqlite3
import json
import re
import math
from collections import defaultdict
from flask import Flask, render_template, request, session, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------
DATABASE = 'accessicourse.db'

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS courses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT,
            professor TEXT,
            teaching_style TEXT,
            workload TEXT,
            accessibility TEXT,
            tags TEXT
        );
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            course_id INTEGER NOT NULL,
            liked INTEGER NOT NULL,
            FOREIGN KEY(course_id) REFERENCES courses(id)
        );
    ''')
    # Seed data if empty
    cur = conn.execute('SELECT COUNT(*) FROM courses')
    if cur.fetchone()[0] == 0:
        seed_courses(conn)
    conn.commit()
    conn.close()

def seed_courses(conn):
    courses = [
        {
            'title': 'Introduction to Cognitive Science',
            'description': 'Explore mind and cognition with flexible deadlines and captioned lectures.',
            'professor': 'Dr. Emily Chen',
            'teaching_style': 'discussion-based, async',
            'workload': 'moderate, frequent breaks',
            'accessibility': 'captioning, sensory-friendly spaces',
            'tags': 'discussion-based async moderate frequent-breaks captioning sensory-friendly'
        },
        {
            'title': 'Data Structures and Algorithms',
            'description': 'Structured problem-solving with clear milestones and recorded lectures.',
            'professor': 'Prof. James Liu',
            'teaching_style': 'lecture-heavy, synchronous',
            'workload': 'heavy, weekly assignments',
            'accessibility': 'captioning, extended time on exams',
            'tags': 'lecture-heavy synchronous heavy captioning extended-time'
        },
        {
            'title': 'Creative Writing Workshop',
            'description': 'Small group discussions with flexible participation options.',
            'professor': 'Dr. Sarah Patel',
            'teaching_style': 'discussion-based, synchronous',
            'workload': 'light, peer feedback',
            'accessibility': 'sensory-friendly spaces, flexible deadlines',
            'tags': 'discussion-based synchronous light sensory-friendly flexible-deadlines'
        },
        {
            'title': 'Introduction to Psychology',
            'description': 'Large lecture with optional discussion sections and full captions.',
            'professor': 'Dr. Michael Brown',
            'teaching_style': 'lecture-heavy, hybrid',
            'workload': 'moderate, weekly quizzes',
            'accessibility': 'captioning, note-taking support',
            'tags': 'lecture-heavy hybrid moderate captioning note-taking'
        },
        {
            'title': 'Environmental Science Lab',
            'description': 'Hands-on fieldwork with sensory-friendly equipment and flexible scheduling.',
            'professor': 'Prof. Lisa Green',
            'teaching_style': 'hands-on, async',
            'workload': 'light, project-based',
            'accessibility': 'sensory-friendly spaces, flexible deadlines',
            'tags': 'hands-on async light project-based sensory-friendly flexible-deadlines'
        },
        {
            'title': 'Philosophy of Mind',
            'description': 'Deep reading discussions with frequent breaks and recorded sessions.',
            'professor': 'Dr. Alan Turing',
            'teaching_style': 'discussion-based, synchronous',
            'workload': 'moderate, weekly readings',
            'accessibility': 'frequent-breaks, captioning, sensory-friendly',
            'tags': 'discussion-based synchronous moderate frequent-breaks captioning sensory-friendly'
        },
        {
            'title': 'Calculus I',
            'description': 'Structured lectures with step-by-step problem solving and extra office hours.',
            'professor': 'Dr. Maria Gonzalez',
            'teaching_style': 'lecture-heavy, synchronous',
            'workload': 'heavy, daily problem sets',
            'accessibility': 'captioning, extended time, quiet exam room',
            'tags': 'lecture-heavy synchronous heavy captioning extended-time quiet-room'
        },
        {
            'title': 'Introduction to Sociology',
            'description': 'Interactive lectures with group projects and flexible participation.',
            'professor': 'Dr. David Kim',
            'teaching_style': 'lecture-heavy, hybrid',
            'workload': 'moderate, group work',
            'accessibility': 'captioning, sensory-friendly spaces, flexible deadlines',
            'tags': 'lecture-heavy hybrid moderate captioning sensory-friendly flexible-deadlines group-work'
        },
        {
            'title': 'Music Theory Fundamentals',
            'description': 'Self-paced modules with optional live sessions and ear-training tools.',
            'professor': 'Prof. Angela White',
            'teaching_style': 'async, hands-on',
            'workload': 'light, weekly exercises',
            'accessibility': 'captioning, sensory-friendly, flexible deadlines',
            'tags': 'async hands-on light captioning sensory-friendly flexible-deadlines'
        },
        {
            'title': 'Neuroscience Seminar',
            'description': 'Advanced seminar with frequent breaks and one-on-one mentoring.',
            'professor': 'Dr. Robert Park',
            'teaching_style': 'discussion-based, synchronous',
            'workload': 'heavy, research paper',
            'accessibility': 'frequent-breaks, captioning, sensory-friendly, flexible deadlines',
            'tags': 'discussion-based synchronous heavy frequent-breaks captioning sensory-friendly flexible-deadlines'
        },
    ]
    for c in courses:
        conn.execute('''
            INSERT INTO courses (title, description, professor, teaching_style, workload, accessibility, tags)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (c['title'], c['description'], c['professor'], c['teaching_style'], c['workload'], c['accessibility'], c['tags']))

# ---------------------------------------------------------------------------
# TF-IDF and recommendation logic
# ---------------------------------------------------------------------------

class SimpleTfIdf:
    def __init__(self):
        self.documents = []
        self.idf = {}
        self.vectors = []

    def add_document(self, text):
        tokens = self._tokenize(text)
        self.documents.append(tokens)

    def fit(self):
        # compute idf
        N = len(self.documents)
        df = defaultdict(int)
        for tokens in self.documents:
            for token in set(tokens):
                df[token] += 1
        self.idf = {token: math.log(N / (1 + count)) + 1 for token, count in df.items()}
        # compute tf-idf vectors
        self.vectors = []
        for tokens in self.documents:
            tf = defaultdict(int)
            for token in tokens:
                tf[token] += 1
            max_tf = max(tf.values()) if tf else 1
            vec = {}
            for token, count in tf.items():
                vec[token] = (count / max_tf) * self.idf.get(token, 1)
            self.vectors.append(vec)

    def _tokenize(self, text):
        # lower case, split on non-alphanumeric, remove short words
        words = re.findall(r'[a-zA-Z]+', text.lower())
        return [w for w in words if len(w) > 2]

    def cosine_similarity(self, vec1, vec2):
        # vec1 and vec2 are dicts
        intersection = set(vec1.keys()) & set(vec2.keys())
        dot = sum(vec1[k] * vec2[k] for k in intersection)
        norm1 = math.sqrt(sum(v**2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v**2 for v in vec2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0
        return dot / (norm1 * norm2)

def build_course_vectors(courses):
    tfidf = SimpleTfIdf()
    for c in courses:
        # combine all attributes into a document
        text = f"{c['teaching_style']} {c['workload']} {c['accessibility']} {c['tags']} {c['description']}"
        tfidf.add_document(text)
    tfidf.fit()
    return tfidf

def get_recommendations(user_prefs_text, session_id='anon'):
    conn = get_db()
    courses = conn.execute('SELECT * FROM courses').fetchall()
    conn.close()

    # Build TF-IDF on courses
    tfidf = build_course_vectors(courses)
    # Add user query as a document (not fitted, just vectorize)
    query_tokens = tfidf._tokenize(user_prefs_text)
    query_vec = {}
    for token in set(query_tokens):
        tf = query_tokens.count(token) / max(1, len(query_tokens))
        query_vec[token] = tf * tfidf.idf.get(token, 1)

    # Compute similarities with feedback boost
    scores = []
    for idx, course in enumerate(courses):
        sim = tfidf.cosine_similarity(query_vec, tfidf.vectors[idx])
        # Apply feedback boost from session
        feedback_boost = get_feedback_boost(session_id, course['id'])
        final_score = sim * (1 + feedback_boost)
        scores.append((final_score, course))

    # Sort by score descending
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:10]

def get_feedback_boost(session_id, course_id):
    conn = get_db()
    cur = conn.execute('SELECT liked FROM feedback WHERE session_id=? AND course_id=?', (session_id, course_id))
    rows = cur.fetchall()
    conn.close()
    # boost: +0.1 per like, -0.1 per dislike
    boost = 0.0
    for row in rows:
        if row['liked']:
            boost += 0.1
        else:
            boost -= 0.1
    return boost

def generate_explanation(course, score, session_id='anon'):
    # Try to use OpenAI if key is set
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        try:
            import openai
            openai.api_key = api_key
            prompt = f"""You are AccessiCourse, a course recommendation assistant for neurodivergent students.
Given a student's preferences and a course, explain why this course might be a good fit.
Preferences: {session.get('last_prefs', 'Not provided')}
Course: {course['title']} taught by {course['professor']}. Teaching style: {course['teaching_style']}. Workload: {course['workload']}. Accessibility: {course['accessibility']}. Description: {course['description']}
Generate a short, encouraging explanation (2-3 sentences)."""
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100
            )
            return response.choices[0].message.content.strip()
        except Exception:
            pass  # fallback to template
    # Fallback explanation
    reasons = []
    prefs = session.get('last_prefs', '').lower()
    if 'discussion' in prefs and 'discussion' in course['teaching_style'].lower():
        reasons.append('you prefer discussion-based learning')
    if 'async' in prefs and 'async' in course['teaching_style'].lower():
        reasons.append('you like asynchronous flexibility')
    if 'frequent breaks' in prefs and 'frequent-breaks' in course['tags']:
        reasons.append('this course offers frequent breaks')
    if 'captioning' in prefs and 'captioning' in course['tags']:
        reasons.append('captioning is available')
    if 'sensory-friendly' in prefs and 'sensory-friendly' in course['tags']:
        reasons.append('sensory-friendly spaces are provided')
    if 'light' in prefs and 'light' in course['workload'].lower():
        reasons.append('the workload is light')
    if 'moderate' in prefs and 'moderate' in course['workload'].lower():
        reasons.append('the workload is moderate')
    if 'heavy' in prefs and 'heavy' in course['workload'].lower():
        reasons.append('the workload is structured and challenging')
    if not reasons:
        reasons.append('it aligns with many of your stated preferences')
    explanation = f"You might like {course['title']} because {', '.join(reasons)}."
    return explanation

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Collect preferences
        teaching_style = request.form.getlist('teaching_style')
        workload = request.form.getlist('workload')
        accessibility = request.form.getlist('accessibility')
        custom_prefs = request.form.get('custom_prefs', '')

        # Build query text
        query_parts = teaching_style + workload + accessibility
        if custom_prefs:
            query_parts.append(custom_prefs)
        query_text = ' '.join(query_parts)

        # Store in session for explanations
        session['last_prefs'] = query_text
        session_id = session.get('session_id', os.urandom(16).hex())
        session['session_id'] = session_id

        recommendations = get_recommendations(query_text, session_id)
        results = []
        for score, course in recommendations:
            explanation = generate_explanation(course, score, session_id)
            results.append({
                'id': course['id'],
                'title': course['title'],
                'description': course['description'],
                'professor': course['professor'],
                'teaching_style': course['teaching_style'],
                'workload': course['workload'],
                'accessibility': course['accessibility'],
                'score': round(score, 3),
                'explanation': explanation
            })
        return render_template('index.html', results=results, prefs={
            'teaching_style': teaching_style,
            'workload': workload,
            'accessibility': accessibility,
            'custom_prefs': custom_prefs
        })

    return render_template('index.html', results=None, prefs={})

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    course_id = data.get('course_id')
    liked = data.get('liked')  # True for thumbs up, False for thumbs down
    session_id = session.get('session_id', 'anon')
    if course_id is not None and liked is not None:
        conn = get_db()
        conn.execute('INSERT INTO feedback (session_id, course_id, liked) VALUES (?, ?, ?)',
                     (session_id, course_id, 1 if liked else 0))
        conn.commit()
        conn.close()
        return jsonify({'status': 'ok'})
    return jsonify({'status': 'error'}), 400

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
# works

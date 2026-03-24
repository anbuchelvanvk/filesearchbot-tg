import os
import telebot
import re
import numpy as np
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from bson import ObjectId

# ---------------- CONFIG ----------------
BOT_TOKEN = os.getenv("BOT_TOKEN")
MONGO_URI = os.getenv("MONGO_URI")
CHANNEL_USERNAME = os.getenv("CHANNEL_USERNAME")
FORCE_CHANNEL = os.getenv("FORCE_CHANNEL")

bot = telebot.TeleBot(BOT_TOKEN)

# ---------------- DATABASE ----------------
client = MongoClient(MONGO_URI)
db = client["qualitypixels"]
songs = db["songs"]

# ---------------- AI MODEL ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------- UTIL ----------------
def extract_keywords(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', '', text)
    return list(set(text.split()))

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def is_joined(user_id):
    try:
        member = bot.get_chat_member(FORCE_CHANNEL, user_id)
        return member.status in ["member", "administrator", "creator"]
    except:
        return False

# ---------------- INDEX CHANNEL ----------------
@bot.channel_post_handler(content_types=['audio', 'document', 'video'])
def index_channel_post(message):
    caption = message.caption or "No Title"
    keywords = extract_keywords(caption)

    if message.audio:
        file_id = message.audio.file_id
        file_type = "audio"
    elif message.document:
        file_id = message.document.file_id
        file_type = "document"
    elif message.video:
        file_id = message.video.file_id
        file_type = "video"
    else:
        return

    embedding = model.encode(caption).tolist()

    songs.insert_one({
        "title": caption,
        "keywords": keywords,
        "file_id": file_id,
        "type": file_type,
        "embedding": embedding
    })

# ---------------- AI SEARCH ----------------
def ai_search(query):
    query_vec = model.encode(query)

    results = []
    for song in songs.find():
        song_vec = np.array(song["embedding"])
        score = cosine_similarity(query_vec, song_vec)

        if score > 0.4:
            results.append((score, song))

    results.sort(reverse=True, key=lambda x: x[0])
    return [r[1] for r in results[:5]]

# ---------------- START ----------------
@bot.message_handler(commands=['start'])
def start(message):
    if not is_joined(message.chat.id):
        markup = InlineKeyboardMarkup()
        markup.add(
            InlineKeyboardButton(
                "📢 Join Channel",
                url=f"https://t.me/{CHANNEL_USERNAME}"
            )
        )
        bot.send_message(message.chat.id, "Join channel to use bot", reply_markup=markup)
        return

    # Handle share link
    if "share_" in message.text:
        song_id = message.text.split("share_")[1]
        send_song_by_id(message.chat.id, song_id)
        return

    bot.send_message(
        message.chat.id,
        "🎧 QualityPixels Bot\n\nUse:\n/req song name"
    )

# ---------------- REQUEST ----------------
@bot.message_handler(commands=['req'])
def request_song(message):
    if not is_joined(message.chat.id):
        bot.send_message(message.chat.id, "Join channel first")
        return

    query = message.text.replace("/req", "").strip()

    if not query:
        bot.send_message(message.chat.id, "Enter song name")
        return

    results = ai_search(query)

    if not results:
        bot.send_message(message.chat.id, "No results found")
        return

    markup = InlineKeyboardMarkup()

    for song in results:
        markup.add(
            InlineKeyboardButton(
                song["title"][:40],
                callback_data=f"get_{song['_id']}"
            )
        )

    bot.send_message(message.chat.id, f"Results for: {query}", reply_markup=markup)

# ---------------- SEND SONG ----------------
def send_song_by_id(chat_id, song_id):
    song = songs.find_one({"_id": ObjectId(song_id)})

    if not song:
        bot.send_message(chat_id, "Not found")
        return

    share_link = f"https://t.me/{bot.get_me().username}?start=share_{song_id}"

    markup = InlineKeyboardMarkup()
    markup.add(
        InlineKeyboardButton(
            "🔗 Share",
            url=f"https://t.me/share/url?url={share_link}"
        )
    )

    caption = f"🎧 {song['title']}\n\n📢 @{CHANNEL_USERNAME}"

    if song["type"] == "audio":
        bot.send_audio(chat_id, song["file_id"], caption=caption, reply_markup=markup)
    elif song["type"] == "document":
        bot.send_document(chat_id, song["file_id"], caption=caption, reply_markup=markup)
    elif song["type"] == "video":
        bot.send_video(chat_id, song["file_id"], caption=caption, reply_markup=markup)

# ---------------- CALLBACK ----------------
@bot.callback_query_handler(func=lambda call: call.data.startswith("get_"))
def handle_callback(call):
    song_id = call.data.split("_")[1]
    send_song_by_id(call.message.chat.id, song_id)

# ---------------- RUN ----------------
print("Bot running...")
bot.infinity_polling()
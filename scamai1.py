import discord 
import torch
import torch.nn as nn
import requests
import os

JINA_API_KEY = os.getenv("your_jina_api_key_here")
DISCORD_TOKEN = os.getenv("your_discord_token_here")

intents = discord.Intents.default()
intents.members = True
intents.message_content = True
bot = discord.Client(intents=intents)

class Brain(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent = nn.Linear(768, 64)
        self.dropout = nn.Dropout(0.2) # This stops the "memorization" (overfitting)
        self.boss = nn.Linear(64, 1)
        
    def forward(self, x):
        # 1. Use ReLU here - it's the professional way to fix the 43% 
        hidden = torch.nn.functional.leaky_relu(self.agent(x), negative_slope=0.01)        
        # 2. Add dropout during training
        hidden = self.dropout(hidden)
        
        # 3. Final Sigmoid for the percentage
        y = torch.sigmoid(self.boss(hidden))
        return y
brain_on=Brain()
brain_on.load_state_dict(torch.load("brain1.pth"))
brain_on.eval()

@bot.event
async def on_ready():
    print(f"\u2705 AI Bot is online! Model ready.")

@bot.event
async def on_message(message):
    if message.author == bot.user :
        return
    X_all=[]
    user_text=message.content
    jina_url = "https://api.jina.ai/v1/embeddings"
    headers = {"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "jina-embeddings-v2-base-en", "input": [user_text]}
    response = requests.post(jina_url, headers=headers, json=payload)
    if response.status_code ==200:
        hallway=response.json()
        datas=hallway["data"]
        X_all=datas[0]['embedding']
        X=torch.tensor(X_all, dtype=torch.float32).unsqueeze(0)
        prediction = brain_on(X)
        print(f"the ai detected {prediction.item()*100}% it spam")
        if prediction.item() >=0.9:
            await message.delete()
            await message.channel.send(f"\u26d4 Suspicious message from {message.author.mention} the Ai detected {prediction.item()*100:.2f}% of that being scam.")
        elif prediction.item() >=0.75:
            await message.channel.send(f"\u26d4 Suspicious message from {message.author.mention} the Ai detected {prediction.item()*100:.2f}% of that being scam.")
    else:
        print(f"error in JINA api")

bot.run(DISCORD_TOKEN)
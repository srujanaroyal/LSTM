import os,pickle,re
import pandas as pd
import streamlit as st
from tensorflow.keras.models import Sequential,load_model
from tensorflow.keras.layers import Embedding,LSTM,Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

MODEL='lstm_sentiment.keras'
TOK='tokenizer.pkl'
MAX_WORDS=2000
MAX_LEN=20

def clean(t):
    return re.sub(r'\s+',' ',re.sub(r'[^a-zA-Z0-9 ]','',str(t).lower())).strip()

def train():
    df=pd.read_csv('sentiment.csv')
    tok=Tokenizer(num_words=MAX_WORDS,oov_token='<OOV>')
    texts=df['text'].apply(clean)
    tok.fit_on_texts(texts)
    X=pad_sequences(tok.texts_to_sequences(texts),maxlen=MAX_LEN,padding='post')
    y=df['label']
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
    m=Sequential([Embedding(MAX_WORDS,64),LSTM(64),Dense(32,activation='relu'),Dense(1,activation='sigmoid')])
    m.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    m.fit(Xtr,ytr,epochs=5,batch_size=8,verbose=0)
    m.save(MODEL)
    pickle.dump(tok,open(TOK,'wb'))

@st.cache_resource
def assets():
    if not os.path.exists(MODEL) or not os.path.exists(TOK):
        train()
    return load_model(MODEL,compile=False),pickle.load(open(TOK,'rb'))

st.title('LSTM Sentiment Analysis')
txt=st.text_area('Enter a sentence')
if st.button('Predict'):
    model,tok=assets()
    seq=pad_sequences(tok.texts_to_sequences([clean(txt)]),maxlen=MAX_LEN,padding='post')
    p=float(model.predict(seq,verbose=0)[0][0])
    st.success('Positive' if p>0.5 else 'Negative')
    st.write(f'Confidence: {max(p,1-p)*100:.2f}%')

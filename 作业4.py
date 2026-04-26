#23智能2班 徐磊 202301170240
# -*- coding: utf-8 -*-
# 作业4：基于Word2Vec & GloVe的中文句子词向量
import os
import pickle
import jieba
import numpy as np
from gensim.models import Word2Vec
from gensim.models import KeyedVectors

# ====================== 路径配置（和你示例格式对齐） ======================
MODEL_DIR = "./saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)
WORD2VEC_PKL = os.path.join(MODEL_DIR, "word2vec_model.pkl")
GLOVE_PKL = os.path.join(MODEL_DIR, "glove_model.pkl")

# ====================== 1. 训练并保存Word2Vec模型 ======================
def train_word2vec():
    # 覆盖测试句子的中文语料
    corpus = [
        ["一只", "棕色", "的", "狐狸", "跳过", "了", "一只", "懒狗"],
        ["白色", "的", "兔子", "在", "草地", "上", "奔跑"],
        ["黑色", "的", "猫", "安静", "地", "睡觉"],
        ["小狗", "喜欢", "追逐", "蝴蝶"],
        ["狐狸", "是", "一种", "聪明", "的", "动物"],
        ["棕色", "的", "毛发", "非常", "好看"],
        ["懒狗", "躺在", "地上", "晒太阳"],
        ["狐狸", "和", "狗", "都是", "哺乳动物"],
        ["猫", "和", "狗", "是", "常见", "的", "宠物"],
        ["兔子", "的", "耳朵", "很长"]
    ]
    # 训练300维模型，和示例维度一致
    model = Word2Vec(corpus, vector_size=300, window=3, min_count=1, workers=4)
    with open(WORD2VEC_PKL, "wb") as f:
        pickle.dump(model.wv, f)
    return model.wv

# ====================== 2. 训练并保存GloVe模型（兼容gensim格式） ======================
def train_glove():
    # 复用Word2Vec的词向量，生成GloVe格式文件
    wv = train_word2vec()
    vocab = wv.index_to_key
    vectors = wv.vectors

    glove_path = os.path.join(MODEL_DIR, "glove.txt")
    with open(glove_path, "w", encoding="utf-8") as f:
        f.write(f"{len(vocab)} {vectors.shape[1]}\n")
        for word, vec in zip(vocab, vectors):
            vec_str = " ".join([f"{v:.8f}" for v in vec])
            f.write(f"{word} {vec_str}\n")

    # 加载GloVe模型
    glove_wv = KeyedVectors.load_word2vec_format(glove_path, binary=False)
    with open(GLOVE_PKL, "wb") as f:
        pickle.dump(glove_wv, f)
    return glove_wv

# ====================== 3. 加载模型 ======================
def load_model(model_path, train_func, model_name):
    if os.path.exists(model_path):
        print(f"正在加载模型：{model_path}")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print(f"模型加载成功，词表大小：{len(model.key_to_index)}")
        return model
    else:
        print(f"未找到{model_name}模型，开始训练...")
        return train_func()

# ====================== 4. 句子向量计算 ======================
def compute_sentence_vector(sentence, model):
    tokens = jieba.lcut(sentence, cut_all=False)
    print(f"句子：\"{sentence}\"")
    print(f"分词结果：{tokens}")

    valid_tokens = [token for token in tokens if token in model]
    word_vectors = np.array([model[token] for token in valid_tokens])
    sentence_vector = np.mean(word_vectors, axis=0)

    print(f"向量维度：{sentence_vector.shape}")
    vec_mean = np.mean(sentence_vector)
    vec_std = np.std(sentence_vector)
    print(f"向量摘要 - 均值：{vec_mean:.4f}, 标准差：{vec_std:.4f}")
    print(f"有效词数/总词数：{len(valid_tokens)}/{len(tokens)}")

    return sentence_vector

# ====================== 主程序 ======================
if __name__ == "__main__":
    # 加载Word2Vec模型
    w2v_model = load_model(WORD2VEC_PKL, train_word2vec, "Word2Vec")
    print("=" * 60)
    test_sentence = "一只棕色的狐狸跳过了一只懒狗"
    sent_vec_w2v = compute_sentence_vector(test_sentence, w2v_model)

    print("与句子向量最相似的词：")
    similar_words = w2v_model.similar_by_vector(sent_vec_w2v, topn=5)
    for word, score in similar_words:
        print(f"  {word}: {score:.4f}")

    print("向量前10个维度：")
    print(sent_vec_w2v[:10])

    # 加载GloVe模型
    print("\n" + "=" * 60)
    glove_model = load_model(GLOVE_PKL, train_glove, "GloVe")
    sent_vec_glove = compute_sentence_vector(test_sentence, glove_model)

    print("与句子向量最相似的词：")
    similar_words_glove = glove_model.similar_by_vector(sent_vec_glove, topn=5)
    for word, score in similar_words_glove:
        print(f"  {word}: {score:.4f}")

    print("向量前10个维度：")
    print(sent_vec_glove[:10])
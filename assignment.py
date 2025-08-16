import pandas as pd
import requests
from bs4 import BeautifulSoup
import re
import os
import argparse
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import cmudict
from nltk.tokenize import sent_tokenize
# Download cmudict if not already

nltk.download('cmudict')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()
def lemmatize_text(text):
        tokens = word_tokenize(text)
        lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
        return ' '.join(lemmatized_tokens)
def noOfWordsInSentence(text):
  return len(word_tokenize(text))
def numberofsentence(text):
   return len(sent_tokenize(text))
d = cmudict.dict()

def count_syllables(word):
    try:
        # cmudict can have multiple pronunciations; take the first
        return max([len([y for y in x if y[-1].isdigit()]) for x in d[word.lower()]])
    except KeyError:
        # word not found in cmudict
        return 0

def count_multi_syllable_words(sentence):
    words = word_tokenize(sentence)
    multi_syllable_words = [w for w in words if count_syllables(w) > 2]
    return len(multi_syllable_words)

def average_words_per_sentence(text):
    # split into sentences
    sentences = sent_tokenize(text)
    # split into words for each sentence
    words = [word_tokenize(s) for s in sentences]
    # count only alphabetic tokens (ignore punctuation)
    word_counts = [len([w for w in sent if w.isalpha()]) for sent in words]

    avg_words = sum(word_counts) / len(word_counts) if sentences else 0
    return avg_words

def syllables_per_word(sentence):
    words = word_tokenize(sentence)
    return {w: count_syllables(w) for w in words if w.isalpha()}

def personal_pronoun_count(text):
    words = word_tokenize(text)
    pos_tags = pos_tag(words)


    pronouns = [word for word, tag in pos_tags if tag in ["PRP", "PRP$"]]

    return len(pronouns)

def average_word_length(text):
    words = [w for w in word_tokenize(text) if w.isalpha()]  # keep only words
    if not words:
        return 0
    total_chars = sum(len(w) for w in words)
    avg_len = total_chars / len(words)
    return avg_len

def main():
    parser = argparse.ArgumentParser(description="Process inputs")

    # positional arguments
    parser.add_argument("file_path", help="Input file path")
    parser.add_argument("words_file_path1", help="Negative words file path")
    parser.add_argument("words_file_path2", help="Positive words file path")
    parser.add_argument("stopwords_dir", help="Stopwords folder path")
    # optional arguments
    parser.add_argument("--verbose", action="store_true", help="Enable verbose mode")

    args = parser.parse_args()

    print("Input1:", args.file_path)
    print("Input2:", args.words_file_path1)
    print("Input3:", args.words_file_path2)
    print("Input3:", args.stopwords_dir)

    if args.verbose:
        print("Verbose mode is ON")

    df = pd.read_excel(args.file_path)

    extracted_data = []

    for index, row in df.iterrows():
        url_id = row['URL_ID']
        url = row['URL']

        try:
            response = requests.get(url)
            response.raise_for_status()  # Raise an exception for bad status codes

            soup = BeautifulSoup(response.content, 'html.parser')

            # Extract title
            title = soup.find('title').get_text() if soup.find('title') else 'No Title Found'

            # Extract article text (adjust selectors based on the website's structure)
            article_text = ""
            # Example: Find all paragraphs within the main article content area
            article_content = soup.find('div', class_='td-post-content tagdiv-type') # Replace with the correct class/id for the article content
            if article_content:
                paragraphs = article_content.find_all('p')
                article_text = '\n'.join([p.get_text() for p in paragraphs])
            else:
                article_text = 'No Article Text Found'

            extracted_data.append({'URL_ID': url_id, 'URL': url, 'Title': title, 'Article Text': article_text})

        except requests.exceptions.RequestException as e:
            print(f"Error processing URL {url}: {e}")
            extracted_data.append({'URL_ID': url_id, 'URL': url, 'Title': 'Error', 'Article Text': 'Error'})


    extracted_df = pd.DataFrame(extracted_data)

    stopwords_set = set()

    for filename in os.listdir(args.stopwords_dir):
        filepath = os.path.join(args.stopwords_dir, filename)
        if os.path.isfile(filepath):
            try:
                with open(filepath, 'r', encoding='ISO-8859-1') as f:
                    for line in f:
                        stopwords_set.add(line.strip())
            except Exception as e:
                print(f"Error reading file {filepath}: {e}")

    processed_articles = []

    for index, row in extracted_df.iterrows():
        article_text = row['Article Text']
        if article_text != 'Error' and article_text != 'No Article Text Found':
            # Tokenize and remove stopwords
            words = re.findall(r'\b\w+\b', article_text.lower())
            filtered_words = [word for word in words if word not in stopwords_set]
            processed_articles.append(' '.join(filtered_words))
        else:
            processed_articles.append(article_text)

    extracted_df['Processed Article Text'] = processed_articles

    # Replace 'your_words_file.txt' with the actual path to your file

    neg_words_set = set()

    try:
        with open(args.words_file_path1, 'r', encoding='ISO-8859-1') as f:
            for line in f:
                neg_words_set.add(line.strip())
    except FileNotFoundError:
        print(f"Error: The file '{args.words_file_path1}' was not found.")
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")


    pos_words_set = set()

    try:
        with open(args.words_file_path2, 'r', encoding='ISO-8859-1') as f:
            for line in f:
                pos_words_set.add(line.strip())


    except FileNotFoundError:
        print(f"Error: The file '{args.words_file_path2}' was not found.")
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")

    extracted_df['lemmatized_text_column'] = extracted_df['Processed Article Text'].apply(lemmatize_text)

    positive_word_counts = []

    for index, row in extracted_df.iterrows():
        article_text = row['lemmatized_text_column']
        if article_text != 'Error' and article_text != 'No Article Text Found':
            words = article_text.split()  # Tokenize the processed text
            positive_count = sum(1 for word in words if word in pos_words_set)
            positive_word_counts.append(positive_count)
        else:
            positive_word_counts.append(0) # Or assign a different value for errors/no text


    extracted_df['Positive Word Count'] = positive_word_counts

    negative_word_counts = []

    for index, row in extracted_df.iterrows():
        article_text = row['lemmatized_text_column']
        if article_text != 'Error' and article_text != 'No Article Text Found':
            words = article_text.split()  # Tokenize the processed text
            positive_count = sum(1 for word in words if word in neg_words_set)
            negative_word_counts.append(positive_count)
        else:
            negative_word_counts.append(0) # Or assign a different value for errors/no text


    extracted_df['Negative Word Count'] = negative_word_counts
    extracted_df['Polarity_score']  = ( extracted_df['Positive Word Count'] - extracted_df['Negative Word Count']) / (( extracted_df['Positive Word Count'] + extracted_df['Negative Word Count']) + 0.000001)
    extracted_df['Subjectivity_Score'] = (extracted_df['Positive Word Count'] + extracted_df['Negative Word Count']) / ( extracted_df['lemmatized_text_column'].apply(noOfWordsInSentence) + 0.000001)
    extracted_df['Average Sentence Length'] = extracted_df['lemmatized_text_column'].apply(noOfWordsInSentence) / extracted_df['Article Text'].apply(numberofsentence)
    extracted_df['Percentage of Complex words'] = extracted_df['Processed Article Text'].apply(count_multi_syllable_words) / extracted_df['Processed Article Text'].apply(noOfWordsInSentence)
    extracted_df['fog index'] = 0.4 * (extracted_df['Average Sentence Length'] + extracted_df['Percentage of Complex words'])
    extracted_df['average_words_per_sentence'] = extracted_df['Processed Article Text'].apply(average_words_per_sentence)
    extracted_df['Complex word count'] = extracted_df['Processed Article Text'].apply(count_multi_syllable_words)
    extracted_df['word count'] = extracted_df['lemmatized_text_column'].apply(noOfWordsInSentence)
    extracted_df['syllables per word'] = extracted_df['lemmatized_text_column'].apply(syllables_per_word)
    extracted_df['Personal Pronouns'] = extracted_df['Processed Article Text'].apply(personal_pronoun_count)
    extracted_df['Avg word length'] = extracted_df['Processed Article Text'].apply(average_word_length)
    extracted_df = extracted_df.drop(columns=['Title', 'Article Text', 'Processed Article Text', 'lemmatized_text_column' ])
    extracted_df.to_excel('output.xlsx', index=False, header=True)

if __name__ == '__main__':
    # python assignment.py "input/Input.xlsx" "input/negative-words.txt" "input/positive-words.txt" "input/stopwords/"
    main()
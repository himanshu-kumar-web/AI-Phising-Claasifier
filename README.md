# AI Phishing & Spam Message Classifier

This project is a machine learning-based spam and phishing detection system built using Python and Scikit-learn. It analyzes text messages and classifies them as either Spam (potentially malicious/phishing) or Ham (legitimate/safe).

The model uses TF-IDF vectorization to convert text into numerical features and a Multinomial Naive Bayes classifier for prediction. It is trained on the SMS Spam Collection dataset and achieves high accuracy on unseen messages.

## Features

* Spam and phishing message detection
* TF-IDF text feature extraction
* Multinomial Naive Bayes classifier
* Interactive message testing
* Performance evaluation using accuracy, precision, recall, and F1-score

## Technologies Used

* Python
* Pandas
* Scikit-learn
* TF-IDF Vectorizer
* Multinomial Naive Bayes

## Example

Input:
"URGENT! Your bank account has been suspended. Click here to verify your account."

Output:
"WARNING: This message looks like a PHISHING/SPAM attack!"

## Future Improvements

* Email phishing detection
* URL analysis
* Web application interface using Flask or Streamlit
* Model deployment to the cloud

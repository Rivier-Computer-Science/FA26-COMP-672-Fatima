\# SMS Spam Detection Using Word and Character-Level TF-IDF Features



\*\*Name:\*\* Bushra Fatima  

\*\*Course:\*\* COMP-672  

\*\*Semester:\*\* Fall 2026



\## Project Overview



This project investigates whether combining word-level and character-level TF-IDF features can improve SMS spam detection using a logistic regression classifier.



Spam messages sometimes contain unusual spellings, unfamiliar words, and modified characters that can make traditional word-based classification difficult. The purpose of this study is to examine whether character-level information provides additional useful evidence for identifying spam messages.



\## Research Question



Does adding character-level TF-IDF features to a word-level logistic regression classifier improve SMS spam detection, particularly for messages containing unfamiliar vocabulary?



\## Intended Application



The project focuses on English SMS messages and is intended to explore techniques that could support mobile messaging spam filters.



The system accepts an SMS message as input and produces a predicted label of spam or legitimate (ham).



\## Dataset



The planned dataset is the SMS Spam Collection from the UCI Machine Learning Repository.



Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection



Dataset provenance, usage conditions, preprocessing procedures, duplicate handling, and split identifiers will be documented during data preparation.



\## Proposed Experimental Methods



\- Baseline: Word-level TF-IDF with logistic regression.

\- Proposed method: Combined word-level and character-level TF-IDF with logistic regression.



Both methods will use the same data splits and comparable classifier settings. The primary experimental difference will be the addition of character-level features.



\## Evaluation Plan



The planned data allocation is approximately 70% training, 15% development, and 15% testing. Related and duplicate messages will be addressed before splitting to reduce data leakage.



Macro F1-score will be the primary evaluation metric. Accuracy, precision, recall, class-level F1-scores, and confusion matrices will provide additional evidence.



An improvement of at least 0.02 in macro F1-score is defined as a practically meaningful improvement for this experiment. A paired bootstrap confidence interval will be used to examine uncertainty.



Model settings will be selected using training and development data before final test evaluation.



A diagnostic analysis will examine performance on messages containing unfamiliar vocabulary. Example-level failure analysis will investigate incorrect predictions and their possible causes.



\## Connection to Course Content



The project draws on concepts from Chapters 2, 4, and 5 of Jurafsky and Martin's Speech and Language Processing, including tokenization, logistic regression, text classification, and vector-based representations.



Detailed chapter connections will be provided in the final report.



\## Development Environment



\- Operating system: Windows 11

\- Python: 3.12

\- Environment management: Conda

\- Machine learning: scikit-learn

\- Data processing: pandas and NumPy

\- Visualization: Matplotlib

\- Software testing: pytest

\- Version control: Git and GitHub



The project is designed to run on a CPU without paid APIs or GPU resources.



\## Development Status



The initial research question, experimental plan, and development environment have been established. Dataset preparation, model implementation, evaluation, and failure analysis are planned for subsequent development stages.



\## Acknowledgments



Generative AI assistance is being used for project planning, technical guidance, and development support. Specific assistance and the student's own contributions will be documented accurately as the project progresses.


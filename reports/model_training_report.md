# Model Training Report

## Dataset

- Dataset size: 773
- Number of intents: 73
- Train/Test split: 618 training samples / 155 testing samples
- Split strategy: 80% training and 20% testing with stratified sampling

## Preprocessing Steps

1. Lowercase conversion
2. Punctuation removal
3. Number removal
4. Special character removal
5. Extra space cleanup
6. NLTK tokenization
7. Stopword removal
8. WordNet lemmatization

## Vectorization

- Feature extractor: TF-IDF Vectorizer
- Experiments: unigram `(1, 1)` and unigram + bigram `(1, 2)`
- Selected configuration: unigram (1, 1)

## Model Comparison

| Model | Vectorizer | Accuracy | Precision | Recall | F1 Score |
| --- | --- | --- | --- | --- | --- |
| Linear SVM | unigram (1, 1) | 0.9871 | 0.9914 | 0.9871 | 0.9862 |
| Random Forest | unigram (1, 1) | 0.9871 | 0.9914 | 0.9871 | 0.9862 |
| Linear SVM | unigram + bigram (1, 2) | 0.9871 | 0.9914 | 0.9871 | 0.9862 |
| Random Forest | unigram + bigram (1, 2) | 0.9871 | 0.9914 | 0.9871 | 0.9862 |
| Logistic Regression | unigram (1, 1) | 0.9806 | 0.9866 | 0.9806 | 0.9792 |
| Logistic Regression | unigram + bigram (1, 2) | 0.9677 | 0.9651 | 0.9677 | 0.9615 |
| Multinomial Naive Bayes | unigram (1, 1) | 0.9419 | 0.9312 | 0.9419 | 0.9295 |
| Multinomial Naive Bayes | unigram + bigram (1, 2) | 0.8710 | 0.8880 | 0.8710 | 0.8616 |

## Best Model

- Best model: Linear SVM
- Accuracy: 0.9871
- Precision: 0.9914
- Recall: 0.9871
- F1 Score: 0.9862
- Training time: 7.50 seconds

## Classification Report

```text
                               precision    recall  f1-score   support

            Academic Calendar       1.00      1.00      1.00         2
                    Admission       1.00      1.00      1.00         2
                       Alumni       1.00      1.00      1.00         2
                 Anti Ragging       1.00      1.00      1.00         2
                   Attendance       1.00      1.00      1.00         3
         Bonafide Certificate       1.00      1.00      1.00         2
                 Bus Facility       1.00      1.00      1.00         2
                    Cafeteria       1.00      1.00      1.00         2
                 Campus Rules       1.00      1.00      1.00         2
                 Certificates       1.00      1.00      1.00         2
                        Clubs       1.00      1.00      1.00         3
          Contact Information       1.00      1.00      1.00         2
                  Counselling       1.00      1.00      1.00         2
                      Courses       1.00      1.00      1.00         2
               Cultural Clubs       1.00      1.00      1.00         2
                  Departments       1.00      1.00      1.00         3
              Digital Library       1.00      1.00      1.00         2
                   Discipline       1.00      1.00      1.00         2
                   Dress Code       1.00      1.00      1.00         2
                   ERP Portal       1.00      1.00      1.00         2
               Education Loan       1.00      1.00      1.00         2
                  Eligibility       1.00      1.00      1.00         2
        Entrepreneurship Cell       1.00      1.00      1.00         2
                       Events       1.00      1.00      1.00         2
                 Examinations       1.00      0.50      0.67         2
                      Faculty       1.00      1.00      1.00         3
                  Fee Payment       1.00      1.00      1.00         3
                Fee Structure       1.00      1.00      1.00         2
                Financial Aid       1.00      1.00      1.00         2
               Grievance Cell       1.00      1.00      1.00         2
                    Gymnasium       1.00      1.00      1.00         2
                   Hackathons       1.00      1.00      1.00         2
                 Holiday List       1.00      1.00      1.00         2
                       Hostel       1.00      1.00      1.00         2
            Hostel Facilities       1.00      1.00      1.00         2
                 Hostel Rules       1.00      1.00      1.00         3
                      ID Card       1.00      1.00      1.00         2
            Incubation Center       1.00      1.00      1.00         2
              Innovation Cell       1.00      1.00      1.00         2
          Internal Assessment       1.00      1.00      1.00         2
       International Students       1.00      1.00      1.00         2
                  Internships       1.00      1.00      1.00         2
                   LMS Portal       1.00      1.00      1.00         2
                 Laboratories       1.00      1.00      1.00         2
            Leave Application       1.00      1.00      1.00         2
                      Library       1.00      1.00      1.00         2
             Medical Facility       1.00      1.00      1.00         2
        Migration Certificate       1.00      1.00      1.00         3
Miscellaneous Student Queries       1.00      1.00      1.00         2
                          NCC       1.00      1.00      1.00         2
                          NSS       1.00      1.00      1.00         2
               Office Timings       1.00      1.00      1.00         2
                      Parking       1.00      1.00      1.00         2
        Placement Eligibility       0.67      1.00      0.80         2
           Placement Training       1.00      1.00      1.00         2
                   Placements       1.00      0.50      0.67         2
                     Research       1.00      1.00      1.00         2
                      Results       1.00      1.00      1.00         2
                  Revaluation       1.00      1.00      1.00         2
                 Scholarships       1.00      1.00      1.00         2
        Semester Registration       1.00      1.00      1.00         2
                     Seminars       1.00      1.00      1.00         2
              Specializations       1.00      1.00      1.00         2
                       Sports       1.00      1.00      1.00         2
                Student Login       1.00      1.00      1.00         3
              Student Support       1.00      1.00      1.00         2
              Technical Clubs       1.00      1.00      1.00         2
                    Timetable       0.67      1.00      0.80         2
            Training Programs       1.00      1.00      1.00         2
         Transfer Certificate       1.00      1.00      1.00         2
                    Transport       1.00      1.00      1.00         3
                        Wi-Fi       1.00      1.00      1.00         2
                    Workshops       1.00      1.00      1.00         2

                     accuracy                           0.99       155
                    macro avg       0.99      0.99      0.99       155
                 weighted avg       0.99      0.99      0.99       155

```

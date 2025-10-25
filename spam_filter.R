library(tm)           # Text mining
library(e1071)        # Naive Bayes classification
library(caret)        # For data splitting and model evaluation 
library(stringr)      # For string operations
library(dplyr)        # For data manipulation

# Read the CSV file containing spam/ham messages       
data <- read.csv("data/spam.csv", stringsAsFactors = FALSE)

# Display the first few rows of the dataset to understand its structure      
str(data)

# EXPLORING AND PREPARING THE DATASET   
# check the column names in the dataset       
colnames(data)

# Rename the columns to "label" (spam/ham)  and "text" (message content)      
colnames(data) <- c("label", "text")
colnames(data)

# Convert the label column to a factor so R knows it represents categories      
data$label <- factor(data$label)

# Check how many spam and ham messages are in the dataset       
table(data$label)

# CLEANING THE TEXT AND CREATING A DOCUMENT-TERM MATRIX(DTM)     
# Create a corpus (collection of all text messages)     
corpus <- VCorpus(VectorSource(data$text))   

# Clean the text in multiple steps using the tm_map function      
corpus_clean <- corpus |> 
  tm_map(content_transformer(tolower)) |>       # Convert text to lowercase
  tm_map(removeNumbers) |>                      # Remove numbers
  tm_map(removePunctuation) |>                  # Remove punctuation marks
  tm_map(removeWords, stopwords("english")) |>  # Remove common English stop words(e.g., "the", "and")
  tm_map(stripWhitespace)                       # Remove unnecessary white spaces


# Create a Document-Term Matrix: a table of word frequencies per message     
dtm <- DocumentTermMatrix(corpus_clean) 

# Show the dimensions of the matrix (number of messages x number of unique words)     
dim(dtm)


# SPLITTING THE DATA AND PREPARING FEATURES FOR NAIVE BAYES       
set.seed(123)     # Setting seed to make the split reproducible    
train_index <- createDataPartition(data$label, p = 0.8, list = FALSE)

# Create training and testing Document-Term Matrices         
dtm_train <- dtm[train_index, ]
dtm_test <- dtm[-train_index, ]  

# Split the labels (spam or ham)         
train_labels <- data$label[train_index]
test_labels <- data$label[-train_index]

# Remove sparse terms to reduce dimensions and keep only frequent words (appearing in at least 1% of messages)        
dtm_train_freq <- removeSparseTerms(dtm_train, 0.99)


# Define a function to convert word counts into "Yes"/"No" (word present or not)        
convert_counts <- function(x) {
  y <- ifelse(x > 0, "Yes", "No")               # If count > 0, mark "Yes
  y <- factor(y, levels = c("No", "Yes"))       # Ensure consistent factor levels
  return(y)
}  

# Apply the conversion function to training data     
train_data <- apply(dtm_train_freq, MARGIN = 2, convert_counts)

# Apply the same transformation to test data using only training vocab           
test_data <- apply(dtm_test[, colnames(dtm_train_freq)], MARGIN = 2, convert_counts)      




# TRAINING THE NAIVE BAYES MODEL AND EVALUATING PERFORMANCE      

# Train the Native Naive model using training data  
model <- naiveBayes(train_data, train_labels)   

# Use the trained model to make predictions on the test data     
predictions <- predict(model, test_data)

# Evaluate the model using a confusion matrix        
confusion <- confusionMatrix(predictions, test_labels)

# Print the evaluation results (accuracy, precision, recall, etc.)        
print(confusion)


# IMPROVING THE MODEL WITH LAPLACE SMOOTHING         
# Train a Naive Bayes model with Laplace smoothing to avoid zero probabilities       
model_laplace <- naiveBayes(train_data, train_labels, laplace = 1)

# Make prediction on the test data using the new model        
pred_laplace <- predict(model_laplace, test_data)

# Evaluate the model performance with a confusion  matrix          
confusionMatrix(pred_laplace, test_labels)































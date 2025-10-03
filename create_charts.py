import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

# Data from your report's confusion matrix
# Order: ['Correct', 'Incorrect', 'Partially Correct']
true_labels = ['Correct'] * (211 + 8 + 15) + \
              ['Incorrect'] * (9 + 423 + 26) + \
              ['Partially Correct'] * (14 + 33 + 78)

predicted_labels = ['Correct'] * 211 + ['Incorrect'] * 8 + ['Partially Correct'] * 15 + \
                   ['Correct'] * 9 + ['Incorrect'] * 423 + ['Partially Correct'] * 26 + \
                   ['Correct'] * 14 + ['Incorrect'] * 33 + ['Partially Correct'] * 78

labels = ['Correct', 'Incorrect', 'Partially Correct']

# Calculate the normalized confusion matrix (showing percentages/recall)
cm = confusion_matrix(true_labels, predicted_labels, labels=labels, normalize='true')

plt.figure(figsize=(8, 6))
sns.heatmap(cm, 
            annot=True,     # Show the numbers in the cells
            fmt='.2%',      # Format as percentages with two decimal places
            cmap='viridis', # Use a different, vibrant color scheme
            xticklabels=labels, 
            yticklabels=labels)

plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.title('Fig. X. Normalized Confusion Matrix (Showing Recall)', fontsize=14)

# Save the figure as a high-resolution image
plt.savefig('figure_X_normalized_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved figure_X_normalized_confusion_matrix.png")
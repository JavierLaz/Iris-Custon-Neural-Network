from main import *
import pandas as pd
data=pd.read_csv("data/cleaned_iris.csv")
random.seed(987)
np.random.seed(987)

"""
def plot(data,hiddenlayers):
    fig,ax=plt.subplots(nrows=2,ncols=5)
    models=[]
    train_data,train_sol,test_data,test_sol=create_train_test(data)
    for i in range(1,6):
        
        NN=Network(i/25.0,4,2,*hiddenlayers)
        models.append(NN)

        records=NN.train(train_data,train_sol)
        tests=NN.test(test_data,test_sol)
        axis0=ax[0,i-1]
        axis1=ax[1,i-1]
        
        #records = NN.test(test_data, test_sol)
        x = list(range(len(records)))
        x2=list(range(len(tests)))

        axis0.plot(x,records)
        axis1.plot(x2,tests)
        axis0.set_title(f"Training|Training rate{i/25.0}")
        axis1.set_title(f"Testing |Training rate{i/25.0}")
   
        #plt.subplot(x, records, marker='o', linestyle='-', color='teal')
        #plt.xlabel("Epochs(1=80epochs)")
        #plt.ylabel("Loss")
        #plt.title(f"Training Progress|Hidden layers: {hiddenlayers}|Training Rate {alpha}")
        #plt.grid(True)
        #plt.tight_layout()
        #plt.figure(figsize=(10, 5))
        #plt.subplot(x2, tests, marker='o', linestyle='-', color='teal')
        #plt.xlabel("Epochs(1=80epochs)")
        #plt.ylabel("Loss")
        #plt.title(f"Training Progress|Hidden layers: {hiddenlayers}|Training Rate {alpha}")
        #plt.grid(True)
        #plt.tight_layout()
    return models
"""

def dataset_test(data):
    train_data, train_sol, test_data, test_sol = create_train_test(data)
    results = []

    for alpha_idx in range(1, 5):  # example alphas
        alpha = alpha_idx / 20.0
        print("Alpha:", alpha)
        NN = Network(alpha, 4, 2, 5)  # input_size=4, output_size=3, hidden_units=5

        NN.train(train_data, train_sol)
        cm = NN.test(test_data, test_sol)  # confusion matrix

        n_classes = cm.shape[0]
        precision = []
        recall = []
        f1_scores = []

        for i in range(n_classes):
            TP = cm[i, i]
            FP = cm[:, i].sum() - TP
            FN = cm[i, :].sum() - TP

            prec = TP / (TP + FP) if (TP + FP) > 0 else 0
            rec = TP / (TP + FN) if (TP + FN) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

            precision.append(prec)
            recall.append(rec)
            f1_scores.append(f1)

        # Store metrics for this alpha
        results.append({
            "alpha": alpha,
            "precision": precision,
            "recall": recall,
            "f1": f1_scores,
            "macro_f1": np.mean(f1_scores)
        })

    return results


# Example usage for multiple datasets
# Replace with real datasets
all_measurements = []

for _ in range(4):
    all_measurements.append(dataset_test(data))

# Print results
for ds_idx, measurements in enumerate(all_measurements):
    print(f"\nDataset {ds_idx+1}:")
    for res in measurements:
        print(f"Alpha {res['alpha']:.3f} | Precision {res['precision']} | Recall {res['recall']} | F1 {res['f1']} | Macro F1 {res['macro_f1']:.3f}")
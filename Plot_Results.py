from sklearn import metrics
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
import cv2 as cv
from prettytable import PrettyTable
from matplotlib.patches import Polygon
import pylab
from sklearn.metrics import roc_curve, auc, confusion_matrix
from prettytable import PrettyTable

no_of_dataset = 3

def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v

def draw_double_needle(ax, x, width, height, color):
    poly_x = [
        x,                    # bottom tip
        x + width / 2,        # bottom right
        x + width / 2,        # upper right
        x,                    # top tip
        x - width / 2,        # upper left
        x - width / 2         # bottom left
    ]

    poly_y = [
        0,                    # bottom tip
        height * 0.15,        # lower body
        height * 0.85,        # upper body
        height,               # top tip
        height * 0.85,        # upper body
        height * 0.15         # lower body
    ]

    polygon = Polygon(
        np.column_stack([poly_x, poly_y]),
        closed=True,
        edgecolor='black',
        linewidth=0.8,
        facecolor=color
    )
    ax.add_patch(polygon)


def Plot_Conv():
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['Terms','TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    for i in range(Fitness.shape[0]):
        Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
        Conv_Graph = np.zeros((Fitness.shape[1], 5))
        for j in range(len(Algorithm) - 1):
            Conv_Graph[j, :] = stats(Fitness[i, j, :])
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------------------- Statistical Report of Dataset - ',(i+1),
              ' --------------------------------------------------')

        print(Table)
        length = np.arange(Fitness.shape[-1])
        Conv_Graph = Fitness[i]
        plt.plot(length, Conv_Graph[0, :], color='#e50000', linewidth=3, markersize=12, label=Algorithm[1])
        plt.plot(length, Conv_Graph[1, :], color='#0504aa', linewidth=3, markersize=12, label=Algorithm[2])
        plt.plot(length, Conv_Graph[2, :], color='#76cd26', linewidth=3, markersize=12, label=Algorithm[3])
        plt.plot(length, Conv_Graph[3, :], color='#b0054b', linewidth=3, markersize=12, label=Algorithm[4])
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, markersize=12, label=Algorithm[5])
        plt.xlabel('Iteration', fontsize=14, fontweight='bold')
        plt.ylabel('Cost Function', fontsize=14, fontweight='bold')
        plt.legend(loc=1, fontsize=12)
        plt.savefig("./Results/Convergence_%s.png" % (i+1))
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('Convergence Curve')
        plt.show(block=False)
        plt.pause(1)
        plt.close()

def Plot_Confusion():
    for n in range(no_of_dataset):
        Actual = np.load('Actual_' + str(n + 1) + '.npy', allow_pickle=True)
        Predict = np.load('Predict_' + str(n + 1) + '.npy', allow_pickle=True)
        if n == 0:
            cm = confusion_matrix(np.asarray(Actual), np.asarray(Predict))
            Classes =['Survival', 'Mortality']
            rot = 0
            fontsizes = 12
        if n == 1:
            cm = confusion_matrix(np.asarray(Actual),np.asarray(Predict))
            Classes = ['Survival', 'Mortality']
            rot = 0
            fontsizes = 12

        if n == 2:
            cm = confusion_matrix(np.asarray(Actual), np.asarray(Predict))
            Classes = ['No Readmission', 'Readmisson']
            rot = 0
            fontsizes = 12


        cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
        fig, ax = plt.subplots(figsize=(8, 6))
        cm_display.plot(ax=ax, cmap='Blues', values_format='d', text_kw={'fontsize': 12, 'fontweight': 'bold'})

        ax.set_xlabel('Predicted labels', fontsize=12, fontweight='bold', labelpad=20)
        ax.set_ylabel('Actual labels', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        ax.set_xticklabels(Classes, fontsize=fontsizes, rotation=rot)
        ax.set_yticklabels(Classes, fontsize=fontsizes)

        plt.tight_layout()
        path = "./Results/Confusion_matrix_%s.png" % (n + 1)
        plt.savefig(path)
        # plt.show()
        plt.show(block=False)
        plt.pause(2)
        plt.close()

def ROC_curve():
    lw = 2
    cls = ['Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    for n in range(no_of_dataset):
        Actual = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True).astype('int')
        colors = cycle(["#fe2f4a", "#0165fc", "#ffff14", "lime", "black"])
        for i, color in zip(range(len(cls)), colors):
            Predicted = np.load('Y_Score_' +str(n+1) +'.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(),Predicted.ravel())
            roc_auc = auc(false_positive_rate1, true_positive_rate1) * 100
            plt.plot(false_positive_rate1, true_positive_rate1, color=color,
                lw=lw, label=cls[i] + ' (AUC = %0.4f)' % roc_auc,)
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=14, fontweight='bold')
        plt.ylabel("True Positive Rate",fontsize=14,fontweight='bold')
        plt.title("ROC Curve")
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('ROC Curve')
        plt.legend(loc="lower right")
        path = "./Results/ROC_Dataset_%s.png" % (n + 1)
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('ROC curve')
        plt.savefig(path)
        plt.show()
        plt.show(block=False)
        plt.pause(2)
        plt.close()

def plot_Fold():
    Eval = np.load('Eval_ALL_Fold.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision',
             'False Positive Rate', 'False Negative Rate',
             'Negative Predictive Value', 'False Discovery Rate',
             'F1 Score', 'macro_f1', 'weighted_f1', 'Matthews Correlation Coefficient',
             'False Omission Rate', 'Prevalence Threshold',
             'Critical Success Index', 'Balanced Accuracy',
             'Fowlkes–Mallows Index', 'Bookmaker Informedness',
             'Markedness', 'lrplus', 'lrminus',
             'Diagnostic Odds Ratio', 'Prevalence']


    Graph_terms = [0, 1, 3, 5,8]
    # Graph_terms = [8]
    BS = ['1', '2', '3', '4', '5']
    Algorithms = ['TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    Classifiers = ['Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    for n in range(Eval.shape[0]):
        for k in range(len(Graph_terms)):
            Graph = Eval[n, :, :, Graph_terms[k] + 4]
            # Algorithm Comparison
            Algorithm_values = [Graph[:, 0], Graph[:, 1], Graph[:, 2], Graph[:, 3], Graph[:, 4]]
            colors = ["#007b91", "#f4d064", "#60416b", "#92d050", 'black']  # same as your chart
            x = np.arange(len(BS))
            width = 0.18
            fig, ax = plt.subplots(figsize=(8, 6))
            for i, (values, color, label) in enumerate(
                    zip(Algorithm_values, colors, Classifiers)):  # Algorithm Batch_size
                bar_pos = x + (i - 1.5) * width # i-1.5
                offset = 0.01
                plt.bar(bar_pos, values - offset, width, label=label, color=color)
                offset = 0.1  # adjust this value as needed
                for xpos, val in zip(bar_pos, values):
                    plt.plot(xpos, val * 1.0, 'o',   # moves marker 2% down
                             markersize=16,
                             markerfacecolor='white',
                             markeredgewidth=2,
                             markeredgecolor='red')
                max_val = np.max(Graph)
                if max_val < 50:
                    ax.set_ylim(0, max_val * 1.1)
                else:
                    ax.set_ylim(np.min(Graph) - 10, max_val + 5)

            plt.xticks(x + width - 0.08, BS, rotation=0)  # Kfold Algorithm
            plt.xlabel('K Fold', fontsize=14, fontweight='bold', color='k', labelpad=10)  # Batch Size Algorithm
            plt.ylabel(Terms[Graph_terms[k]], fontsize=14, fontweight='bold', color='k', labelpad=10)
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.grid(axis='y', linestyle='--', alpha=0.4)
            ax.set_axisbelow(True)
            dot_markers = [plt.Line2D([2], [2], marker='o', color='w', markerfacecolor=color, markersize=12) for color
                           in colors]
            plt.legend(dot_markers, Algorithms, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10,
                       frameon=False, ncol=2, prop={'weight': 'bold'})  # Algorithm Batch_size
            plt.tight_layout()
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('Batch Size variation (Mean) vs ' + Terms[Graph_terms[k]])
            path = "./Results/Dataset %s Fold %s ALG.png" % (n + 1, Terms[Graph_terms[k]])

            plt.savefig(path)
            # plt.show()
            plt.show(block=False)
            plt.pause(1)
            plt.close()

            Mtd_values = [Graph[:5, 5], Graph[:5, 6], Graph[:5, 7], Graph[:5, 8], Graph[:5, 4]]
            colors_mtd = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", 'black']  # same as your chart
            x = np.arange(len(BS))
            width = 0.18
            fig, ax = plt.subplots(figsize=(8, 6))
            for i, (values, color, label) in enumerate(zip(Mtd_values, colors_mtd, Classifiers)):  # Algorithm Batch_size
                bar_pos = x + (i - 1.5) * width
                offset = 0.01
                plt.bar(bar_pos, values - offset, width, label=label, color=color)
                offset = 0.1  # adjust this value as needed
                for xpos, val in zip(bar_pos, values):
                    plt.plot(xpos, val * 1.0, 'o',  # moves marker 2% down
                             markersize=16,
                             markerfacecolor='white',
                             markeredgewidth=2,
                             markeredgecolor='red')
                max_val = np.max(Graph)
                if max_val < 50:
                    ax.set_ylim(0, max_val * 1.1)
                else:
                    ax.set_ylim(np.min(Graph) - 10, max_val + 5)
            plt.xticks(x + width - 0.08, BS, rotation=0)  # Kfold Algorithm
            plt.xlabel('K Fold', fontsize=14, fontweight='bold', color='k', labelpad=10)  # Batch Size Algorithm
            plt.ylabel(Terms[Graph_terms[k]], fontsize=14, fontweight='bold', color='k', labelpad=10)
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.grid(axis='y', linestyle='--', alpha=0.4)
            ax.set_axisbelow(True)
            dot_markers = [plt.Line2D([2], [2], marker='o', color='w', markerfacecolor=color, markersize=12) for color
                           in colors_mtd]
            plt.legend(dot_markers, Classifiers, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=10,
                       frameon=False, ncol=2, prop={'weight': 'bold'})  # Algorithm Batch_size
            plt.tight_layout()
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('Batch Size variation (Mean) vs ' + Terms[Graph_terms[k]])
            path = "./Results/Dataset %s Fold %s Mtd.png" % (n + 1, Terms[Graph_terms[k]])
            plt.savefig(path)
            # plt.show()
            plt.show(block=False)
            plt.pause(1)
            plt.close()

def Plot_EP_Tables():
    Eval = np.load('Eval_ALL_EP.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Recall', 'Specificity', 'Precision', 'False Positive Rate', 'False Negative Rate',
             'Negative Predictive Value', 'False Discovery Rate', 'F1 Score',
             'Matthews Correlation Coefficient', 'False Omission Rate', 'Prevalence Threshold',
             'Critical Success Index', 'Balanced Accuracy', 'Fowlkes–Mallows Index', 'Bookmaker Informedness',
             'Markedness', 'lrplus', 'lrminus', 'Diagnostic Odds Ratio', 'Prevalence']

    Table_Term = [0, 1, 3, 4, 5, 6, 11]
    ACT = ['20', '40', '60', '80', '100']
    Algorithm = ['EP', 'TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    Classifier = ['EP','Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    for n in range(no_of_dataset):
        for k in range(len(Table_Term)):
            value = Eval[n, :, :, Table_Term[k] + 4]
            Table = PrettyTable()
            Table.add_column(Algorithm[0], ACT)
            for j in range(len(Algorithm) - 1):
                Table.add_column(Algorithm[j + 1], value[:, j])
            print('--------------------------------------------------', str(Terms[Table_Term[k]]),
                  'EPOCH vs Algorithm Comparison Dataset ' + str(
                      n + 1) + ' --------------------------------------------------')
            print(Table)
            Table = PrettyTable()
            Table.add_column(Classifier[0], ACT)
            for j in range(len(Classifier) - 1):
                Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1])
            print('-------------------------------------------------- ', str(Terms[Table_Term[k]]),
                  'EPOCH  vs Classifier Comparison Dataset ' + str(
                      n + 1) + ' --------------------------------------------------')
            print(Table)


def Plot_Computational_time():
    Training_Time = np.load('Training_time.npy', allow_pickle=True)
    Testing_Time = np.load('Testing_time.npy', allow_pickle=True)
    Computational_time = Training_Time + Testing_Time
    Algorithm = ['Time', 'TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    Classifier = ['Time', 'Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    C_time = ['Computational Time (Mins)']
    Train_time = ['Training Time (Mins)']
    Test_time = ['Testing Time (Mins)']
    Inference_time = ['Inference Time (ms/sample)']
    for n in range(Training_Time.shape[0]):
        value = Training_Time[n]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Train_time)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------',
              ' Training Time of Algorithm Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Train_time)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- ',
              'Training Time of Classifier Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

    for n in range(Testing_Time.shape[0]):
        value = Testing_Time[n]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Test_time)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------',
              ' Testing Time of Algorithm Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Test_time)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- ',
              'Testing Time of Classifier Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

    for n in range(Computational_time.shape[0]):
        value = Computational_time[n]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], C_time)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------',
              ' Computational Time of Algorithm Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], C_time)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- ',
              'Computational Time of Classifier Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

    for n in range(Computational_time.shape[0]):
        value = Testing_Time[n].copy()
        Targets = np.load('Targets_'+str(n+1)+'.npy', allow_pickle=True)  #
        # Targets = np.load('Targets.npy', allow_pickle=True)

        num_test_samples = len(Targets)
        # Convert minutes -> milliseconds/sample
        value = (value * 60 * 1000) / num_test_samples

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Inference_time)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------',
              ' Inference Time of Algorithm Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Inference_time)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- ',
              'Inference Time of Classifier Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

def Plot_Computational_Space():
    Computational_time = np.load('Computational_Space.npy', allow_pickle=True)
    Algorithm = ['Computational Space', 'TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    Classifier = ['Computational Space', 'Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    C_time = ['Computational Space (KB)']
    for n in range(Computational_time.shape[0]):
        value = Computational_time[n]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], C_time)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, :])
        print('--------------------------------------------------',
              ' Computational Space of Algorithm Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], C_time)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- ',
              'Computational Space of Classifier Comparison of Dataset ' + str(
                  n + 1) + ' --------------------------------------------------')
        print(Table)


def Plot_Fold_Mean_Std():
    Eval = np.load('Eval_ALL_Fold.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Recall', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR',  'F1-Score',
             'MCC']
    Algorithm = ['TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    Method = ['Deep-CFL', 'XG-FedAIT ', 'DenseNet121-ViT-B32 ', 'SAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
    for n in range(Eval.shape[0]):
        value = Eval[n, :, :, 4:]
        from scipy.stats import t
        Alg_Value = value[:, :5, :]
        n_runs = Alg_Value.shape[0]
        mean_values = np.mean(Alg_Value, axis=0)
        std_values = np.std(Alg_Value, axis=0, ddof=1)
        sem_values = std_values / np.sqrt(n_runs)
        confidence = 0.95
        t_value = t.ppf((1 + confidence) / 2, df=n_runs - 1)
        ci_values = sem_values * t_value
        Table = PrettyTable()
        Table.add_column("Metrics", Terms)
        for i, method in enumerate(Algorithm):
            result_col = []
            for j in range(len(Terms)):
                mean_val = mean_values[i, j]
                std_val = std_values[i, j]
                ci_val = ci_values[i, j]
                text = (
                    f"{mean_val:.2f} ± {std_val:.2f}\n"
                    f"(CI: ±{ci_val:.2f})"
                )
                result_col.append(text)
            Table.add_column(method, result_col)
        print("-------------------------------------------------------------")
        print('Dataset ' + str(n + 1))
        print(" Algorithm Performance Comparison (Mean ± Std with 95% CI)")
        print("-------------------------------------------------------------")
        print(Table)
        print("-------------------------------------------------------------")

        Mtd_Value = value[:, 5:, :]
        n_runs = Mtd_Value.shape[0]
        mean_values = np.mean(Mtd_Value, axis=0)
        std_values = np.std(Mtd_Value, axis=0, ddof=1)
        sem_values = std_values / np.sqrt(n_runs)
        confidence = 0.95
        t_value = t.ppf((1 + confidence) / 2, df=n_runs - 1)
        ci_values = sem_values * t_value
        Table = PrettyTable()
        Table.add_column("Metrics", Terms)
        for i, method in enumerate(Method):
            result_col = []
            for j in range(len(Terms)):
                mean_val = mean_values[i, j]
                std_val = std_values[i, j]
                ci_val = ci_values[i, j]
                text = (
                    f"{mean_val:.2f} ± {std_val:.2f}\n"
                    f"(CI: ±{ci_val:.2f})"
                )
                result_col.append(text)
            Table.add_column(method, result_col)
        print("-------------------------------------------------------------")
        print('Dataset ' + str(n + 1))
        print(" Classifier Performance Comparison (Mean ± Std with 95% CI)")
        print("-------------------------------------------------------------")
        print(Table)
        print("-------------------------------------------------------------")

def Plot_Fitness():
    from scipy.stats import stats
    for n in range(no_of_dataset):
        conv = np.load('Fitness.npy', allow_pickle=True)[n]
        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Algorithm = ['TDO-ASAP-RPT-1-OSS-AFAPL', 'AFOA-ASAP-RPT-1-OSS-AFAPL', 'WOA-ASAP-RPT-1-OSS-AFAPL', 'POA-ASAP-RPT-1-OSS-AFAPL', 'REPO-ASAP-RPT-1-OSS-AFAPL']
        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        # ANOVA test across all algorithms
        print('Dataset ' + str(n + 1))
        Alg = ['Terms', Algorithm[0], Algorithm[1], Algorithm[2], Algorithm[3], Algorithm[4]]
        f_val, p_val = stats.f_oneway(*[conv[j, :] for j in range(len(Alg) - 1)])
        print(f"One-way ANOVA: F = {f_val:.4f}, p = {p_val:.4e}")
        if p_val < 0.05:
            print("→ Significant difference detected between algorithms (p < 0.05)")
        else:
            print("→ No significant difference detected (p ≥ 0.05)")

        # Pairwise t-tests between algorithms
        ttest_table = PrettyTable()
        ttest_table.field_names = ["Algorithm Pair", "t-value", "p-value"]
        for i in range(len(Alg) - 1):
            for j in range(i + 1, len(Alg) - 1):
                t_stat, p_val = stats.ttest_ind(conv[i, :], conv[j, :])
                ttest_table.add_row(
                    [f"{Alg[i + 1]} vs {Alg[j + 1]}", round(t_stat, 4), f"{p_val:.4e}"])
        print(ttest_table)


if __name__ == '__main__':
    Plot_Conv()
    Plot_Confusion()
    ROC_curve()
    plot_Fold()
    Plot_EP_Tables()
    Plot_Fold_Mean_Std()
    Plot_Fitness()
    Plot_Computational_Space()



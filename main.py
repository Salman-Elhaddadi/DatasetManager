import pandas as pd
import matplotlib.pyplot as plt



class Dataset:
    def __init__(self ,file ,df=None):

        self.file = file
        self.df = pd.read_csv(self.file)

    def header(self):

        print("\n", self.df.info())
        print("The shape of Dataframe", self.df.shape)
        print(f"\nNumber of numerique colomnes: {self.df.select_dtypes(include="number").shape[1]}")
        print(f"Number of text colomnes: {self.df.select_dtypes(include="object").shape[1]}")


    def nettoyage(self):

        self.obj_clm = self.df.select_dtypes(include="object").columns
        self.df[self.obj_clm] = self.df[self.obj_clm].fillna("Unknown")

        self.num_clm = self.df.select_dtypes(include="number").columns
        self.df[self.num_clm] = self.df[self.num_clm].fillna(self.df[self.num_clm].mean()).astype("int")

        self.df = self.df.drop_duplicates()
        print("\n", self.df.isna().sum())
            
        return f"\n{self.df}"
    
    def normalisation(self):
        maximum = self.df[self.num_clm].max()
        minimum = self.df[self.num_clm].min()

        self.df[self.num_clm] = (self.df[self.num_clm] - minimum) / (maximum - minimum)

        return f"\nNormalisation of numerique colomnes(ML): \n{self.df[self.num_clm]}"
    
    def save_to_csv(self, filename):

        self.df.to_csv(filename, index=False)
        return f"\nDataset saved as {filename}"

    
    
class Dataspliter(Dataset):
    def __init__(self, file, df=None):
        super().__init__(file, df)

    def calc(self):
        train = self.df.sample(frac=0.8, random_state=1)
        test = self.df.drop(train.index)

        return f"\nNb lignes pour l'entrainement: {len(train)}\
            \nNb lignes pour le test: {len(test)}"
    
class Visualisation(Dataset):
    def __init__(self, file, df=None):
        super().__init__(file, df)

    def quick_analysis(self):
        
        num_comn = self.df.select_dtypes(include="number").columns
        txt_comn = self.df.select_dtypes(include="object").columns
        mean = self.df[num_comn].mean()

        fig, axs = plt.subplots(1, 2)

        axs[0].bar(num_comn, mean)
        axs[0].set_title("Bars of numerique colomnes")

        for con in num_comn:
            axs[1].scatter(self.df.index, self.df[con], label=con)

        axs[1].set_title("Scatter of numerique data")
        axs[1].set_xlabel("Index")
        axs[1].set_ylabel("Values")
        axs[1].legend()

        
        for ctx in txt_comn:

            counts = self.df[ctx].value_counts()
            plt.figure()
            plt.bar(counts.index, counts.values)
            plt.title(f"Distribution of {ctx}")
            plt.xlabel("Valeurs")
            plt.ylabel("Fréquence")
            plt.xticks(rotation=45)


        plt.tight_layout()
        plt.show()



        
if __name__ == "__main__":
    data = Dataset("mydata.csv")
    viva = Dataspliter("mydata.csv")
    plot = Visualisation("mydata.csv")
    data.header()
    print(data.nettoyage())
    print(data.normalisation())
    print(viva.calc())
    plot.quick_analysis()
    print(data.save_to_csv("clean_data.csv"))



        
"""Interfaz sencilla para usar un modelo entrenado localmente."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from main import predict

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('FakeNewsLab 2.0'); self.geometry('760x520')
        self.model=tk.StringVar(value='resultados_isot/modelo.joblib')
        ttk.Label(self,text='Detección automática de noticias falsas',font=('Arial',18,'bold')).pack(pady=12)
        row=ttk.Frame(self); row.pack(fill='x',padx=16)
        ttk.Entry(row,textvariable=self.model).pack(side='left',fill='x',expand=True)
        ttk.Button(row,text='Seleccionar modelo',command=self.choose).pack(side='right')
        ttk.Label(self,text='Pega una noticia en inglés:').pack(anchor='w',padx=16,pady=(16,4))
        self.text=tk.Text(self,height=12,wrap='word'); self.text.pack(fill='both',expand=True,padx=16)
        ttk.Button(self,text='Clasificar',command=self.classify).pack(pady=10)
        self.result=tk.StringVar(value='Selecciona un modelo entrenado y escribe una noticia.')
        ttk.Label(self,textvariable=self.result,wraplength=700,justify='left').pack(padx=16,pady=10)
        ttk.Label(self,text='La predicción no verifica hechos. Usa solo modelos propios de confianza.').pack(pady=8)
    def choose(self):
        p=filedialog.askopenfilename(filetypes=[('Modelo Joblib','*.joblib')]);
        if p: self.model.set(p)
    def classify(self):
        try:
            text=self.text.get('1.0','end').strip()
            if not text: raise ValueError('Introduce una noticia.')
            r=predict(Path(self.model.get()),text)
            self.result.set(f"Modo: {r['modo']} | Clase estimada: {r['etiqueta']} | Probabilidad de clase falsa: {r['probabilidad_modelo_falsa']:.1%}\n{r['advertencia']}")
        except Exception as e: messagebox.showerror('Error',str(e))
if __name__=='__main__': App().mainloop()

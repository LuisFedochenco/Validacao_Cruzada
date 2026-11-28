# \# Validação Cruzada Estratificada e Curvas ROC/AUC

# 

# Projeto da disciplina de \*\*\[nome da disciplina]\*\* – Ciência da Computação, UNIVEM (Centro Universitário Eurípides de Marília).

# 

# \*\*Integrantes:\*\* \[Nome 1], \[Nome 2], \[Nome 3]

# \*\*Professor(a):\*\* \[nome]

# 

# \## Descrição

# 

# O projeto compara a \*\*validação cruzada k-fold tradicional\*\* com a \*\*versão estratificada\*\* e analisa o desempenho de três classificadores por meio de \*\*curvas ROC e da área sob a curva (AUC)\*\*.

# 

# Perguntas que o trabalho responde:

# 

# \- A estratificação muda a estimativa de desempenho de um modelo?

# \- O que acontece quando as classes são muito desbalanceadas?

# \- Como interpretar curvas ROC e AUC ao comparar modelos?

# 

# \## Tecnologias utilizadas

# 

# \- Python 3

# \- scikit-learn (modelos, validação cruzada e métricas)

# \- NumPy e pandas (dados e tabelas)

# \- Matplotlib (gráficos)

# \- Google Colab / Jupyter Notebook

# 

# \## Estrutura do repositório

# 

# | Arquivo | Descrição |

# |---|---|

# | `Validacao\_Cruzada\_ROC\_AUC\_Colab.ipynb` | Notebook explicado, pronto para o Google Colab |

# | `main.py` | Mesmo experimento em um único script Python |

# | `requirements.txt` | Bibliotecas necessárias |

# | `proporcao\_folds.png`, `roc\_por\_fold.png`, `roc\_comparacao.png` | Gráficos gerados |

# | `Artigo\_Validacao\_Cruzada\_ROC\_AUC.pdf` | Artigo técnico |

# 

# \## Como executar

# 

# \*\*Google Colab (recomendado):\*\* abra o arquivo `.ipynb` no Colab e clique em \*Ambiente de execução → Executar tudo\*. Não é necessário instalar nada.

# 

# \*\*Localmente:\*\*

# 

# ```bash

# pip install -r requirements.txt

# python main.py

# ```

# 

# Os resultados são reproduzíveis, pois todos os experimentos usam a semente aleatória `42`.

# 

# \## Metodologia

# 

# \*\*Dataset:\*\* Breast Cancer Wisconsin (Diagnostic), incluído no scikit-learn. São 569 amostras e 30 atributos numéricos. A classe positiva (1, benigno) tem 357 amostras (62,7%) e a classe 0 (maligno) tem 212 (37,3%).

# 

# \*\*Modelos:\*\* Regressão Logística, Random Forest (200 árvores) e SVM com kernel RBF. Regressão Logística e SVM usam padronização dos atributos dentro de um \*pipeline\*, evitando vazamento de informação entre treino e teste.

# 

# \*\*Validação:\*\* `KFold` e `StratifiedKFold` com 10 folds, embaralhamento e 5 repetições com sementes diferentes (50 valores de AUC por combinação).

# 

# \*\*Métrica:\*\* AUC. Também são geradas curvas ROC por fold (Regressão Logística, 5 folds estratificados) e por modelo (previsões \*out-of-fold\*, 10 folds estratificados).

# 

# \*\*Experimento extra:\*\* versão desbalanceada do dataset, com 223 amostras e apenas 11 positivas (4,9%), para observar o efeito da estratificação.

# 

# \## Resultados

# 

# \### KFold × StratifiedKFold (dataset original)

# 

# | Modelo | Validação | AUC média | Desvio padrão |

# |---|---|---|---|

# | Regressão Logística | KFold | 0,9948 | 0,0095 |

# | Regressão Logística | StratifiedKFold | 0,9955 | 0,0062 |

# | Random Forest | KFold | 0,9916 | 0,0117 |

# | Random Forest | StratifiedKFold | 0,9914 | 0,0115 |

# | SVM (RBF) | KFold | 0,9948 | 0,0092 |

# | SVM (RBF) | StratifiedKFold | 0,9961 | 0,0052 |

# 

# \- As AUC médias são praticamente iguais nos dois tipos de validação.

# \- A estratificação reduziu o desvio padrão na Regressão Logística e no SVM; no Random Forest ficou praticamente igual.

# \- Proporção de positivos por fold: de 52,6% a 70,2% no KFold e de 61,4% a 63,2% no StratifiedKFold (global: 62,7%).

# 

# !\[Proporção de classes por fold](proporcao\_folds.png)

# 

# \### Curvas ROC

# 

# Regressão Logística, 5 folds estratificados: AUC entre 0,985 e 1,000, média de 0,995 ± 0,005.

# 

# !\[ROC por fold](roc\_por\_fold.png)

# 

# AUC com previsões \*out-of-fold\* (10 folds estratificados): Regressão Logística 0,9947, SVM 0,9947 e Random Forest 0,9896.

# 

# !\[Comparação de ROC](roc\_comparacao.png)

# 

# \### Dataset desbalanceado (4,9% de positivos)

# 

# | Validação | Folds sem AUC\* | AUC média | Desvio padrão |

# |---|---|---|---|

# | KFold | 13 de 50 | 0,9878\*\* | 0,0292\*\* |

# | StratifiedKFold | 0 de 50 | 0,9836 | 0,0401 |

# 

# \\\* Folds de teste com apenas uma classe, nos quais a AUC não pode ser calculada.

# \\\*\* Calculado apenas com os 37 folds válidos, portanto não é diretamente comparável.

# 

# \## Conclusões

# 

# \- A estratificação mantém a proporção das classes em todos os folds e dá estimativas mais estáveis para dois dos três modelos.

# \- Com classes muito desbalanceadas, o KFold comum pode gerar folds de teste sem exemplos positivos, impedindo o cálculo da AUC; o StratifiedKFold evita esse problema.

# \- Com poucos positivos, a AUC continua instável: a estratificação ajuda, mas não substitui ter mais dados da classe minoritária.

# 

# \## Limitações

# 

# \- O dataset é fácil (AUC próxima de 1), então as diferenças entre modelos são pequenas.

# \- Não foram feitos testes estatísticos entre as médias.

# \- O experimento desbalanceado usa uma única amostra aleatória e apenas a Regressão Logística.

# \- Em dados muito desbalanceados, convém complementar a AUC com a curva Precisão-Recall.

# 

# \## Referências

# 

# \- FAWCETT, T. An introduction to ROC analysis. \*Pattern Recognition Letters\*, v. 27, n. 8, p. 861-874, 2006.

# \- HANLEY, J. A.; MCNEIL, B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. \*Radiology\*, v. 143, n. 1, p. 29-36, 1982.

# \- KOHAVI, R. A study of cross-validation and bootstrap for accuracy estimation and model selection. \*IJCAI\*, 1995.

# \- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. \*Journal of Machine Learning Research\*, v. 12, p. 2825-2830, 2011.

# \- SAITO, T.; REHMSMEIER, M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. \*PLoS ONE\*, v. 10, n. 3, 2015.

# \- STREET, W. N.; WOLBERG, W. H.; MANGASARIAN, O. L. Nuclear feature extraction for breast tumor diagnosis. \*IS\&T/SPIE\*, v. 1905, 1993.




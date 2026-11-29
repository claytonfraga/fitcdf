# fitcdf (Distribution Lab)

O **fitcdf** (Distribution Lab) é uma biblioteca Python para quem precisa comparar
distribuições univariadas numa mesma amostra, registrar as hipóteses de ajuste
e examinar quais modelos merecem investigação. Foi feito para estatísticos e
analistas que já trabalham com verossimilhança, critérios de informação e
diagnósticos de aderência. A API pública (`import fitcdf`) é a interface
principal e pode ser importada em notebooks e scripts. O CLI `fitcdf` usa a
mesma análise por coluna e oferece relatórios, tabelas e gráficos para uso
interativo ou em lote (o módulo `distribution_lab` e o comando `distribution-lab`
continuam disponíveis como aliases de compatibilidade).

Você fornece o seu próprio dataset (informando a pasta onde o arquivo está —
com `--arquivo` / `arquivo` opcional quando a pasta contiver mais de um CSV — ou
o caminho direto do arquivo CSV) ou passa uma amostra em memória, e indica
explicitamente qual coluna (ou colunas) deseja avaliar a aderência (*fit*).
Você também pode informar a pasta de resultados (`--resultados` no CLI /
`diretorio_resultados` na API); **caso não informe, a biblioteca cria e salva
obrigatoriamente os resultados na pasta atual de execução em
`fit_results_<nomedataset>`** (em que `<nomedataset>` é o nome sanitizado do
arquivo do dataset, sem extensão), preservando subpastas por execução e por
feature sem sobrescrever execuções anteriores.

A biblioteca estima os parâmetros, registra tentativas incompatíveis ou falhas
de convergência e ordena os ajustes elegíveis por natureza e método. Na versão
0.4.0, o catálogo reúne 135 famílias, sendo 131 do SciPy e quatro Weibull
truncadas próprias. A comparação é exploratória e depende da amostra, do
conjunto de candidatas e das restrições. [Contrato da análise por coluna](specs/003-analise-agnostica/especificacao.md#organização-do-pipeline) ·
[Fundamentação científica](docs/references.md).

> **Escopo do pacote instalado:** os datasets mantidos no repositório
> (`dataset/`) e os scripts em `scripts/` (`preparar_datasets.py`,
> `preparar_saude.py`, `avaliar_datasets.py`, `analisar_datasets.py`) existem
> exclusivamente para a etapa de desenvolvimento e validação da biblioteca e
> **não acompanham a biblioteca instalada** (nem o wheel, nem o sdist, nem as
> dependências opcionais publicadas). Nos exemplos abaixo, caminhos em
> `dataset/` referem-se apenas às amostras de validação do repositório fonte;
> substitua-os pela pasta ou pelo arquivo CSV do seu próprio dataset.

## Instalar

> **Publicação no PyPI (planejada):** o pacote oficial no PyPI é **`fitcdf`**
> (`pip install fitcdf`), estruturado segundo as boas práticas do PyPA, mas
> **ainda não foi publicado**. Por enquanto, instale localmente a partir do
> repositório fonte ou de um wheel gerado em `dist/`.

Com Python 3.11 ou posterior, crie um ambiente virtual e instale a biblioteca
`fitcdf` e o comando `fitcdf` (os aliases de compatibilidade `distribution_lab`
e `distribution-lab` também são instalados):

```sh
python3 -m venv .venv

# Instalação padrão a partir da raiz do repositório clonado:
.venv/bin/python -m pip install .

# Ou em modo editável durante desenvolvimento local:
# .venv/bin/python -m pip install -e .

# Ou diretamente a partir do wheel pré-construído (quando presente em dist/):
# .venv/bin/python -m pip install dist/fitcdf-0.4.0-py3-none-any.whl

.venv/bin/fitcdf --versao
```

## Como usar a biblioteca em Python

A API pública pode ser importada diretamente de `fitcdf` (ou de
`distribution_lab`, mantido como alias de compatibilidade):

```python
from fitcdf import (
    analisar_dataset,
    comparar_distribuicoes,
    plotar_distribuicoes,
)
```

Informe o caminho do seu arquivo CSV ou a pasta onde ele está (usando o
parâmetro opcional `arquivo="meu_arquivo.csv"` caso a pasta tenha mais de um
CSV) e indique explicitamente em `colunas` quais colunas deseja avaliar a
aderência (*fit*).

Por padrão (`salvar_artefatos=True`), ao omitir `diretorio_resultados` a
biblioteca cria e salva **obrigatoriamente** os relatórios, CSVs e gráficos na
pasta atual de execução em `./fit_results_<nomedataset>`. Se preferir escolher
outro destino, informe `diretorio_resultados="minha_pasta_resultados"`. Em
scripts, proteja o ponto de entrada com `if __name__ == "__main__":` porque a
biblioteca utiliza processos trabalhadores paralelos.

```python
from pathlib import Path

from fitcdf import (
    analisar_dataset,
    comparar_distribuicoes,
    plotar_distribuicoes,
)


def main() -> None:
    # 1. Pasta ou arquivo CSV do seu dataset sem `diretorio_resultados`:
    #    grava obrigatoriamente em ./fit_results_<nomedataset>
    analise_padrao = analisar_dataset(
        "examples/observations.csv",  # ou pasta do dataset + arquivo="meu_arquivo.csv"
        colunas=["value"],
        familias=["lognorm", "gamma", "norm"],
        tipo="continuo",
        metodo="verossimilhanca",
        criterio="aic",
        semente=20261028,
        tempo_limite=30,
        trabalhadores=1,
    )
    coluna = analise_padrao["colunas"]["value"]
    print("Estado:", coluna["estado"])
    if "comparacao" in coluna:
        vencedor = coluna["comparacao"]["classificacoes"][0]["ajustes"][0]
        print(
            "Vencedora:",
            vencedor["familia"],
            "AIC:",
            vencedor["aic"],
            "KS:",
            vencedor["diagnosticos"]["ks"]["estatistica"],
        )
    pasta_feature = Path(analise_padrao["artefatos"]["features"]["value"])
    print("Relatório gerado em:", pasta_feature / "relatorio.md")

    # 2. Mesmo fluxo escolhendo uma pasta de resultados personalizada:
    analisar_dataset(
        "examples/observations.csv",
        colunas=["value"],
        diretorio_resultados="minha_pasta_resultados",
        familias=["lognorm", "gamma", "norm"],
        tipo="continuo",
        metodo="verossimilhanca",
        criterio="aic",
        semente=20261028,
        tempo_limite=30,
        trabalhadores=1,
    )

    # 3. Amostra já em memória + plotagem seletiva:
    observacoes = [0.4, 0.8, 1.1, 1.7, 2.1, 2.9, 3.8, 5.2, 6.4, 8.1]
    comparacao = comparar_distribuicoes(
        observacoes,
        familias=["lognorm", "gamma", "norm"],
        tipo="continuo",
        semente=20261028,
        trabalhadores=1,
    )
    plotagem = plotar_distribuicoes(
        observacoes,
        "amostra_em_memoria",
        comparacao,
        comparacao["tentativas"],
        diretorio_resultados="minha_pasta_resultados",
    )
    print("Gráficos gerados em:", plotagem["diretorio"])


if __name__ == "__main__":
    main()
```

### Script pronto de exemplo (`examples/usar_biblioteca.py`)

O repositório inclui o script completo [examples/usar_biblioteca.py](examples/usar_biblioteca.py),
que demonstra os três fluxos acima (pasta padrão `./fit_results_<nomedataset>`,
pasta personalizada via `diretorio_resultados`, e comparação em memória com
`comparar_distribuicoes` + `plotar_distribuicoes`) exibindo vencedora, AIC, KS e
os caminhos exatos dos relatórios e gráficos gerados:

```sh
# Execução imediata com a amostra mínima de exemplo (examples/observations.csv, coluna "value"):
.venv/bin/python examples/usar_biblioteca.py

# Execução com o seu próprio arquivo CSV:
.venv/bin/python examples/usar_biblioteca.py \
  --entrada caminho/do/seu_dataset.csv \
  --coluna nome_da_coluna

# Execução apontando para uma pasta com múltiplos CSVs e pasta de resultados própria:
.venv/bin/python examples/usar_biblioteca.py \
  --entrada caminho/da/pasta_dataset \
  --arquivo meu_arquivo.csv \
  --coluna nome_da_coluna \
  --resultados minha_pasta_resultados \
  --familias lognorm gamma norm
```

`analisar_dataset` devolve um dicionário com o perfil do arquivo, o estado de
cada coluna e os caminhos em `artefatos` (ou sem gravar arquivos se você passar
`salvar_artefatos=False`). Quando há comparação, `classificacoes` contém os
rankings e `tentativas` inclui também as falhas e incompatibilidades. Consulte
sempre `coluna["estado"]` antes de acessar `comparacao` em dados próprios.

## Executar no terminal

O comando principal de linha de comando é `fitcdf` (`distribution-lab` permanece
disponível como alias de compatibilidade com as mesmas opções).

`fitcdf analisar` recebe a pasta do seu dataset ou o caminho direto do arquivo CSV
(com `--arquivo` opcional quando a pasta tiver mais de um CSV) e a seleção
explícita das colunas em `--colunas`, gerando relatório, CSV de tentativas e
gráficos por coluna. Este exemplo usa as mesmas três candidatas da análise em
Python (substitua o caminho pelo seu próprio dataset):

```sh
# Informando o arquivo CSV diretamente:
.venv/bin/fitcdf analisar dataset/nist_lognormal/dados.csv \
  --colunas valor --familias lognorm gamma norm --tipo continuo \
  --semente 20261028 --trabalhadores 1 --tempo-limite 30

# Ou informando a pasta do dataset (use --arquivo se houver mais de um CSV na pasta):
.venv/bin/fitcdf analisar dataset/nist_lognormal --arquivo dados.csv \
  --colunas valor --familias lognorm gamma norm --tipo continuo \
  --resultados minhas_saidas --semente 20261028 --trabalhadores 1 --tempo-limite 30
```

O comando mínimo exige somente o dataset (pasta ou arquivo CSV) e `--colunas`.
Por padrão, avalia o catálogo completo sob ambas as naturezas, estima por máxima
verossimilhança, ordena por AIC e aplica 600 segundos por tentativa. **Quando
`--resultados` não for informado, os resultados são gravados obrigatoriamente na
pasta atual de execução em `fit_results_<nomedataset>`** (por exemplo,
`./fit_results_dados/` para `dados.csv`), com subpastas próprias por execução e
por feature, sem sobrescrever execuções anteriores. Para dados próprios, informe
um CSV UTF-8 com cabeçalho e ao menos duas observações finitas distintas na
coluna. `--separador` e `--decimal` permitem configurar o formato. O relatório
registra células inválidas e ausências que impedem o ajuste.

**A solução inteira é agnóstica ao dataset.** Nome de coluna, dataset, caminho
ou reconhecimento de valores de uma base não podem determinar famílias,
hipóteses, parâmetros, limites, algoritmos ou backend. Os datasets em `dataset/`
e os scripts em `scripts/` são usados somente no desenvolvimento e validação do
repositório e não fazem parte da biblioteca instalada. O motor usa propriedades
genéricas da amostra, do catálogo e dos recursos; renomear a coluna ou trocar o
arquivo preservando os mesmos dados e opções não muda parâmetros, métricas ou
ranking. Hipóteses e metadados científicos exigidos por um modelo são opções
explícitas do usuário, como probabilidades ou número de ensaios da
Poisson-binomial, e nunca regras especiais associadas a uma base conhecida.

Valores inteiros também podem resultar de arredondamento de medidas contínuas,
como nos [modelos STAR, DOI 10.1214/20-EJS1707](https://doi.org/10.1214/20-EJS1707).
Um modelo inadequado pode apresentar métricas finitas ou bom ajuste aparente;
o pipeline não usa isso como detector infalível de tipo. Famílias contínuas e
discretas têm rankings separados, pois AIC de densidade e massa não permite
comparação direta. Hipóteses e referências com DOI estão na
[especificação 009](specs/009-padroes-e-natureza-dos-dados/especificacao.md).

Para consultar somente o ranking de uma coluna no terminal, use `comparar`.
Aqui cada observação é a quantidade de dezenas pares em um concurso.

```sh
.venv/bin/fitcdf comparar dataset/brasil_mega_sena/dados.csv \
  --coluna quantidade_pares --tipo discreto --familias hypergeom binom poisson \
  --limites dataset/brasil_mega_sena/limites_referencia.json
```

Para consultar o catálogo e a ajuda:

```sh
.venv/bin/fitcdf catalogo
.venv/bin/fitcdf comparar --help
```

## Configurar a comparação

| Decisão | Opção Python | Opção CLI |
| --- | --- | --- |
| Selecionar CSV em uma pasta | `arquivo="dados.csv"` (opcional se houver só 1 CSV) | `--arquivo dados.csv` |
| Escolher pasta de resultados | `diretorio_resultados="minha_pasta"` (omissão grava em `<cwd>/fit_results_<nomedataset>`) | `--resultados minha_pasta` (omissão grava em `<cwd>/fit_results_<nomedataset>`) |
| Delimitar as candidatas | `familias`, `excluidas` | `--familias`, `--excluir` |
| Avaliar massa, densidade ou ambas | `tipo="discreto"`, `"continuo"` ou `"ambos"` | `--tipo discreto`, `continuo` ou `ambos` |
| Definir a estimação | `metodo` | `--metodo verossimilhanca`, `momentos`, `quantis`, `distancia`, `espacamentos` ou `todos` |
| Ordenar ajustes por verossimilhança | `criterio="aic"`, `"aicc"` ou `"bic"` | `--ordenar-por aic`, `aicc` ou `bic` |
| Delimitar ou fixar parâmetros | `limites={"uniform": {"loc": [0, 0], "scale": [1, 1]}}` | `--limites caminho.json` |
| Reproduzir a parte aleatória | `semente=20261028` | `--semente 20261028` |
| Pedir calibração de aderência | `replicas_aderencia=19` | `--replicas-aderencia 19` |
| Limitar a execução | `tempo_limite=30`, `orcamento=6000` | `--tempo-limite 30 --orcamento 6000` |

O mapa de limites usa família, parâmetro e intervalo `[inferior, superior]`.
Extremos iguais fixam o parâmetro. No exemplo a seguir, a uniforme de referência
da RAND tem `loc=0` e `scale=1`. O BIC desta execução usa esses parâmetros fixos
e os parâmetros livres da normal. Examine os limites efetivos no relatório.
[Ficha da referência uniforme](dataset/nist_uniforme/metadados.json).

```sh
.venv/bin/fitcdf comparar dataset/nist_uniforme/dados.csv \
  --coluna valor --tipo continuo --familias uniform norm --ordenar-por bic \
  --limites dataset/nist_uniforme/limites_referencia.json --detalhes
```

Momentos, quantis e distância são experimentais em famílias contínuas. Seus
rankings usam a discrepância descritiva de Cramér–von Mises. `espacamentos`
contínuo usa a média negativa dos logaritmos dos espaçamentos acumulados,
com bordas e empates tratados pela regra comum do RF10. O ranking discreto
permanece em grupo separado. As famílias discretas podem oferecer
verossimilhança e espaçamentos conforme o catálogo. A Poisson-binomial exige
configuração própria. [Opções por família e escala de ordenação](specs/001-ranking-distribuicoes/especificacao.md).

Para ordenar pelo objetivo de espaçamentos, informe o método explicitamente.

```sh
.venv/bin/fitcdf comparar dataset/nist_lognormal/dados.csv \
  --coluna valor --tipo continuo --familias lognorm weibull_2p_trunc_esq \
  --metodo espacamentos --semente 20261028 --tempo-limite 30
```

Por padrão, `replicas_aderencia=0` mantém diagnósticos descritivos. Com réplicas
positivas, o bootstrap paramétrico simula do modelo ajustado e repete a
estimação em cada réplica quando aplicável. A rodada abaixo exercita o caminho
de calibração. Dezenove réplicas oferecem resolução limitada para valores-p.
Confira as réplicas válidas, as falhas e as hipóteses antes de interpretar o
resultado. O prazo por tentativa inclui o bootstrap.

```sh
.venv/bin/fitcdf comparar dataset/nist_lognormal/dados.csv \
  --coluna valor --tipo continuo --familias lognorm --semente 20261028 \
  --replicas-aderencia 19 --tempo-limite 30 --detalhes
```

## Interpretar ranking e diagnósticos

Leia primeiro o destaque da primeira colocada pelo critério e depois compare a
diferença de pontuação e o suporte relativo das alternativas. Em um grupo
comparável, **o menor AIC ou BIC ocupa a primeira posição** no ranking pelo
respectivo critério. O percentual de Akaike é suporte relativo entre as
candidatas, e não probabilidade de a distribuição ser verdadeira. Se apenas uma
candidata participa, 100% decorre da normalização. A conclusão deve indicar junto
do resultado se a adequação absoluta ainda não foi confirmada por teste calibrado.

As decisões têm consequências diferentes:

| Decisão | O que verificar |
| --- | --- |
| Participa da comparação | Pontuação finita e verificações de restrição; isso não é aprovação estatística da aderência. |
| Ajuste com ressalva | Regra e evidência, como proximidade de limite artificial ou extremo do suporte estimado. O aviso não prova invalidade nem bloqueia automaticamente a comparação. |
| Estimativa excluída | Motivo numérico ou estrutural explícito, como log-probabilidade não finita, singularidade detectada ou otimização não concluída. Métricas já calculadas continuam disponíveis. |
| Não aplicável por suporte | Condição exigida pela família e evidência dos dados: por exemplo, quantos valores são fracionários quando a família exige inteiros. Nenhum valor é arredondado. |
| Cálculo não concluído | Motivo informado pelo provedor, prazo ou interrupção. Não interpretar ausência de métricas como ajuste ruim calculado. |

AIC e BIC combinam a log-verossimilhança maximizada com uma penalização por
parâmetros livres. Compare esses valores na mesma amostra, natureza e grupo
de estimação. KS mede a maior diferença absoluta entre a ECDF e a CDF ajustada.
Um KS de `0,081` representa 8,1 pontos percentuais de afastamento máximo.
As medidas podem ordenar as mesmas candidatas de formas diferentes.

```sh
.venv/bin/fitcdf comparar dataset/nist_normal/dados.csv \
  --coluna valor --tipo continuo --familias norm logistic --semente 20261028 \
  --tempo-limite 30
```

Na amostra RAND de 500 observações, a normal foi a primeira colocada pelo AIC
(`1442,76` contra `1452,53`). A logística foi a **mais aderente segundo KS**
(`0,0369` contra `0,0398`). As duas estimam dois parâmetros. Nesse caso, a
logística reduziu a discrepância máxima da acumulada, enquanto a normal
obteve log-verossimilhança maior. Leia a posição pelo critério solicitado e use
o KS e os gráficos para examinar onde o modelo difere dos dados. Uma restrição
numérica pode excluir uma candidata com KS menor. A adequação absoluta exige
um teste calibrado com hipóteses aplicáveis. [Proveniência da amostra normal](dataset/nist_normal/metadados.json).

Uma observação positiva próxima de zero não invalida, por si só, Exponencial,
Gama ou Weibull com localização fixada em zero. Suporte natural conhecido,
extremo estimado e limite artificial da busca são objetos diferentes. O corte
universal de `0,01%` da amplitude não demonstra regularidade e deixa de ser regra
de exclusão. A proximidade de limites motiva análise de sensibilidade, sem
anunciar que o produto executou reajustes que não ocorreram. Fundamentação:
[Cavanaugh e Neath, DOI 10.1002/wics.1460](https://doi.org/10.1002/wics.1460) e
[Mitchell, Allman e Rhodes, preprint, DOI 10.48550/arXiv.2211.04136](https://doi.org/10.48550/arXiv.2211.04136).

Os parâmetros recebem significado conforme a família: `p` na Hiperbólica
generalizada é um parâmetro de cauda e pode ser negativo; não é uma probabilidade
de sucesso. `c` em Bradford não é automaticamente o coeficiente Weibull.
Crystal Ball informa a transição entre o núcleo gaussiano e sua cauda; quando
ela fica fora dos dados, a informação sobre os parâmetros da cauda pode ser
limitada. Uma população grande tampouco demonstra independência ou homogeneidade.
O [parecer e os requisitos científicos](specs/011-regularidade-suporte-e-parametros/especificacao.md)
registram os exemplos observados, as correções e sua aceitação.

### Parâmetros e métricas explicados

Para cada distribuição, o `relatorio.md` e o console com `--detalhes`
mostram cada parâmetro com rótulo, significado, valor,
intervalo de busca e se é livre ou fixo, e cada métrica com valor e
significado. O `resultado.json` traz o mesmo conteúdo em `semantica`.

| Métrica | O que significa |
| --- | --- |
| log L | Soma dos logaritmos das densidades ou massas para observações independentes. Valores maiores favorecem ajustes ao comparar a mesma amostra e a mesma medida. |
| k | Parâmetros livres; fixos não contam. |
| AIC = 2k − 2 log L | Critério de informação. Em seu grupo, o menor valor fica em primeiro. |
| AICc | Correção de amostra finita, disponível para n > k + 1. Sua validade depende do modelo. |
| BIC = k ln n − 2 log L | Penalização de ln n por parâmetro livre. Em seu grupo, o menor valor fica em primeiro. |
| Δ | Diferença para a primeira colocada, na unidade do critério de ordenação. |
| wᵢ | Peso de Akaike normalizado entre as candidatas do ranking por AIC. |
| KS, CvM, AD, χ² | Discrepâncias descritivas entre dados e modelo quando aplicáveis. [Referências](docs/references.md) |

### Análise e marcação gráfica de Kolmogorov-Smirnov (KS) no CDF

A estatística de Kolmogorov–Smirnov mede a discrepância uniforme máxima entre
a função de distribuição empírica $F_n(x)$ e a CDF ajustada $F(x)$.

$$D_{KS} = \sup_{x \in \mathbb{R}} |F_n(x) - F(x)|$$

Nos gráficos de CDF, “Mais aderente segundo KS” identifica a candidata com o
menor KS descritivo entre as avaliadas para a anotação. O segmento em $x^*$ liga
o par de acumuladas avaliado no ponto ou seus limites à esquerda, conforme o
lado em que ocorre o maior afastamento.
O ranking mantém o critério de ordenação escolhido. Valores-p exigem
calibração apropriada. [Especificação do KS](specs/007-analise-grafica-kolmogorov-smirnov/especificacao.md).

## Controlar análise e apresentação

O padrão é estimação por verossimilhança e ordenação por AIC crescente.
A apresentação usa **Rich** para organizar contexto, acompanhamento, ranking,
auditoria das tentativas e conclusão em painéis e tabelas adaptáveis. O ranking
lista todas as posições por padrão; `--limite N` restringe a exibição e
`--detalhes` mostra parâmetros e métricas com seus significados.

Antes de iniciar os ajustes, confira o resumo da feature: observações válidas,
ausentes e inválidas, faixa entre mínimo e máximo, média, mediana, desvio padrão,
primeiro e terceiro quartis e quantidade de valores fracionários. Essa leitura
permite verificar se a coluna e a escala correspondem ao que você pretende
analisar; valores ausentes não são removidos silenciosamente para viabilizar
uma análise.

No acompanhamento, cada distribuição informa explicitamente o método e suas
subetapas: preparação, estimação, parâmetros obtidos e diagnósticos. As subetapas
têm recuo e destaque próprios. Os coeficientes aparecem quando a estimação os
produz; uma família incompatível pode terminar ainda na preparação. Mesmo com
trabalhadores paralelos, cada evento identifica distribuição e método, permitindo
acompanhar mensagens intercaladas. Cada tentativa tem prazo máximo de dez minutos.

O acompanhamento deve manter o **líder provisório** entre ajustes já concluídos,
separado por feature, método e natureza contínua/discreta. Esse líder pode mudar
à medida que outras famílias terminam; não é acompanhado de peso de Akaike
parcial como se fosse confiança definitiva. As setas ajudam a ler as métricas:
`↓` significa que menor é melhor naquele grupo; `↑` indica maior, como na
log-verossimilhança. Parâmetros, tempo e contagens não recebem seta de qualidade.

Em terminal compatível, um indicador de atividade de zero a dez pontos pode
mostrar que uma tarefa continua ativa, com tempo e etapa corrente. Ele não é
percentual concluído nem prova de uma nova avaliação do otimizador. O painel
da líder provisória permanece na área de acompanhamento,
com método, critério, pontuação e ressalvas, enquanto outras famílias são
estimadas. Rich Live atualiza essa região e mantém os eventos no histórico.
Todos os painéis adaptam o corpo e títulos longos à largura atual. Em janelas
baixas, o painel completo é publicado no histórico, sem cortar conteúdo,
imediatamente e depois a cada 15 segundos; ao ampliar a janela, o modo vivo retorna.
A região transitória é limpa no encerramento.
Arquivos, pipes e `--sem-progresso` não recebem animação repetitiva.

Números usam milhares e vírgula decimal (`210.623,75`), sem notação científica.
Telas estreitas recebem cartões verticais, preservando nomes e valores. Cores
são opcionais em terminais compatíveis; `--sem-cor` e `NO_COLOR` as desativam.
Arquivos e pipes recebem saída sem ANSI. O andamento fica em `stderr`, sem
ETA linear; o heartbeat é restrito à linha transitória de um TTY e
`--sem-progresso` o desativa junto dos eventos. A precisão numérica
integral permanece no JSON.

Ao final, abra a pasta indicada para cada feature: comece por `relatorio.md`,
compare `densidade.png`, `acumulada.png` e `quantis.png`, e examine os demais
gráficos listados na conclusão. `resultados.csv` permite filtrar tentativas e
`resultado.json` preserva os detalhes numéricos. O
[contrato do console](specs/010-console-legivel/especificacao.md) especifica
regras, evidências e cenários de validação. A adoção de Rich se apoia nas
[capacidades de tabelas adaptáveis documentadas](https://rich.readthedocs.io/en/stable/tables.html);
a comparação com bibliotecas interativas está na especificação.

## Weibull truncadas (2P e 3P, à esquerda e à direita)

As quatro extensões usam a Weibull condicionada ao intervalo retido. Para
$x>\gamma$ e $z=(x-\gamma)/\sigma$, a Weibull completa tem
$F(x)=1-e^{-z^c}$. Para $x\le\gamma$, vale $F(x)=0$.
[Parametrização e fórmulas](specs/006-weibull-truncada-e-plotagem/especificacao.md).

| Identificador | Parâmetros | Suporte | Densidade |
| --- | --- | --- | --- |
| `weibull_2p_trunc_esq` | `c`, `trunc_esq` ($t_L$), `scale`; `loc=0` fixo | $[t_L,\infty)$ | $f(x)/S(t_L)$ |
| `weibull_2p_trunc_dir` | `c`, `trunc_dir` ($t_R$), `scale`; `loc=0` fixo | $(0,t_R]$ | $f(x)/F(t_R)$ |
| `weibull_3p_trunc_esq` | `c`, `trunc_esq`, `loc` ($\gamma$), `scale` | $[t_L,\infty)$ | $f(x)/S(t_L)$ |
| `weibull_3p_trunc_dir` | `c`, `trunc_dir`, `loc` ($\gamma$), `scale` | $(\gamma,t_R]$ | $f(x)/F(t_R)$ |

```sh
.venv/bin/fitcdf comparar dataset/nist_fadiga_aluminio/dados.csv --coluna valor \
  --familias weibull_min weibull_2p_trunc_esq weibull_2p_trunc_dir weibull_3p_trunc_esq weibull_3p_trunc_dir
```

- Com corte livre e extremo amostral admissível, a verossimilhança condicional
  leva o corte esquerdo ao mínimo e o direito ao máximo. Esse resultado se
  refere ao corte. A estimação da locação tem restrições próprias.
  [Charernkavanich e Cohen, 1984](https://doi.org/10.1080/03610928408828723).
- As versões 2P exigem dados estritamente positivos (`loc=0`).
- Na 3P à esquerda com forma 1, a distribuição condicional independe de
  `loc` para um mesmo corte e escala. Esse caso ilustra por que a posição no
  ranking e a identificação dos parâmetros precisam de avaliações próprias.

## Plotar distribuições escolhidas

`plotar` (e `plotar_distribuicoes` na API pública em `fitcdf`, com alias
`distribution_lab`) desenha
somente as famílias que você escolher (até 10) sobre os **dados reais**:
histograma e PDF/PMF ajustadas, e a **linha dos dados acumulados** (ECDF em
degraus) com banda DKW 95% e as CDFs ajustadas. Assim como `analisar`, aceita o
caminho direto do CSV ou a pasta do dataset (com `--arquivo` opcional quando a
pasta contiver mais de um CSV).

```sh
# Ajusta só as famílias escolhidas
.venv/bin/fitcdf plotar dataset/nist_fadiga_aluminio/dados.csv --coluna valor \
  --familias weibull_min weibull_2p_trunc_esq weibull_3p_trunc_dir fatiguelife

# Reutiliza parâmetros já estimados pelo analisar (sem reajuste)
.venv/bin/fitcdf plotar dataset/nist_fadiga_aluminio --arquivo dados.csv --coluna valor \
  --familias weibull_min,weibull_2p_trunc_esq \
  --resultado fit_results_dados/<execucao>/<feature>/resultado.json --formato-imagem svg
```

Saída em `<pasta_resultados>/plot-<UTC>-<id>/<feature>/` — em que
`<pasta_resultados>` é a pasta informada em `--resultados` /
`diretorio_resultados` ou, se omitida, obrigatoriamente
`<pasta_atual>/fit_results_<nomedataset>`: `pdf`, `cdf`, `pdf_cdf`
(`png` 200 DPI, `pdf` ou `svg`), `parametros.md` e `plotagem.json`. A marcação
“Mais aderente segundo KS” destaca a curva com menor KS do conjunto plotado.
Use `--sem-marcacao-ks` para omitir a anotação. Famílias ausentes do
`--resultado` ou que falharam são listadas com motivo. Em um ajuste novo, Δ
e pesos pertencem ao ranking ajustado no comando. Ao reutilizar `--resultado`,
os valores exportados refletem os rankings de origem.

Execução real com a base NIST de fadiga do alumínio (n = 101):

![PDF e CDF das Weibull sobre os dados reais](docs/imagens/plotar_fadiga_aluminio.png)

## Limites numéricos e ocorrências

Os ajustes usam busca com limites finitos, localizações fixas ou estimadas
conforme a família e sementes reproduzíveis. Consulte
[provedor científico](docs/provedor-cientifico.md) para as regras completas.
Os limites influenciam os resultados; use `--detalhes` para inspecioná-los ou
`--limites examples/limites.json` para personalizar intervalos e parâmetros fixos.

**Cada tentativa tem teto de dez minutos**, incluindo inicialização, ajuste,
diagnósticos e bootstrap. Ao excedê-lo, o trabalhador é encerrado e a fila
continua. Para reduzir esse prazo, informe `--tempo-limite 30`, por exemplo.
Valores maiores que 600 segundos ficam limitados ao teto.

O CLI cria um log JSONL em `logs/<execução>.jsonl` e anuncia o caminho no console.
Use `--log caminho/execucao.jsonl` para escolher outro arquivo. Os registros são
acrescentados sem apagar execuções anteriores. O evento `timeout` contém IDs da
execução e tentativa, família, método, feature, PID, etapa ativa, tempo, limite,
semente, orçamento e confirmação do encerramento. O hash da amostra auxilia a
rastreabilidade; os valores brutos não são gravados. Consulte a
[especificação de timeout e auditoria](specs/013-timeout-e-auditoria/especificacao.md). O orçamento de avaliações do otimizador é
independente do prazo e também é configurável por `--orcamento`.

Uma tentativa pode convergir, falhar, ser incompatível, não ter método disponível
ou exceder o tempo. Tudo é contabilizado; ausência de ajuste não é escondida.
Avisos de fronteira preservam os valores e as restrições e pedem investigação;
não excluem automaticamente uma estimativa apenas por proximidade. Evidências
de falha ou de pico singular podem impedir a recomendação, com justificativa.
O sucesso segue o indicador real do otimizador: objetivo finito não significa
convergência. Não há garantia de encontrar
o ótimo global ou ajustar qualquer distribuição a qualquer conjunto de dados.

Paralelismo e GPU são capacidades distintas. Processos trabalhadores executam
famílias independentes; threads BLAS/LAPACK precisam de controle para evitar
concorrência excessiva. O modo automático de trabalhadores é limitado
inicialmente a oito e deve registrar o valor efetivo. Os ajustes `stats.fit`
do SciPy 1.17.0 usam NumPy; instalar CuPy não transfere todo o catálogo para GPU.
Operações adaptadas, como diagnósticos compatíveis, devem declarar backend,
dispositivo e fallback CPU, sem retirar famílias da análise.

A placa pode ser reconhecida pelo driver e ainda falhar ao inicializar CUDA.
Nessa situação o processamento continua em CPU com motivo explícito. Ganho
de desempenho exige medição incluindo transferência e sincronização. Reutilizar
CDF em valores repetidos, reconstruindo a amostra completa, pode evitar trabalho
redundante sem subamostrar os dados. O
[contrato de desempenho e acompanhamento](specs/012-paralelismo-aceleracao-e-acompanhamento/especificacao.md)
separa requisitos de alegações que dependem de benchmark real.

## Exportar e automatizar

Toda execução do comando `analisar` salva automaticamente o arquivo tabular `resultados.csv`
no diretório de cada feature, ao lado de `relatorio.md`, `resultado.json` e dos gráficos.
O CSV utiliza delimitador **ponto e vírgula (`;`)**, trazendo o identificador da família na
primeira coluna (`familia`), o **nome legível da distribuição na segunda coluna (`nome`)**,
e todas as métricas estatísticas ($k$, $\ln L$, AIC, AICc, BIC, $\Delta$, $w_i$, $D_{KS}$, $x^*$,
$F_n(x^*)$, $F(x^*)$, CvM, AD, $\chi^2$, tempo, avaliações, parâmetros) nas demais colunas.

Também é possível exportar diretamente pelo terminal com `--formato csv`:

```sh
# Exportar CSV delimitado por ponto e vírgula (;)
.venv/bin/fitcdf comparar examples/observations.csv --coluna value --formato csv --saida resultados.csv

# Exportar JSON estruturado
.venv/bin/fitcdf comparar examples/observations.csv --coluna value --formato json --saida resultado.json
```

JSON usa esquema `2.0` e inclui catálogo, configuração, parâmetros, limites,
rankings e tentativas. Progresso usa stderr. Para substituir arquivo existente,
é necessário `--substituir`. Use `--sem-progresso` em automações silenciosas.
A apresentação mantém a hierarquia sem cores; `--sem-cor` e `NO_COLOR` desativam cores opcionais em TTY. Terminais estreitos
recebem cartões em vez de tabela. Saída ASCII é usada quando a codificação não
suporta acentos. Ctrl+C encerra trabalhadores e preserva relatório parcial.

Códigos de saída: 0 quando há ranking elegível; 2 para entrada/configuração
inválida; 3 quando não há ajuste elegível; 130 para interrupção. Falhas parciais
são destacadas mesmo quando o código é zero.

## Desenvolvimento e execução computacional

Para editar o pacote e executar a suíte de testes e o gate de qualidade no
repositório fonte, instale as dependências de qualidade (e, se for executar os
scripts de preparo das bases locais de validação, o grupo de desenvolvimento
`dev-datasets`):

```sh
.venv/bin/python -m pip install -e ".[qualidade]" --group dev-datasets
.venv/bin/python -m pytest -q
```

O grupo `dev-datasets`, a pasta `dataset/` e os scripts em `scripts/` são
exclusivos da etapa de desenvolvimento e validação e **não** integram o pacote
distribuído.

### Engenharia e empacotamento da biblioteca (pronta para PyPI)

O empacotamento segue as recomendações atuais do PyPA para bibliotecas Python,
com nome oficial **`fitcdf`** no PyPI (mantendo `distribution_lab` /
`distribution-lab` como aliases de compatibilidade):

- **Layout `src/`** (`src/fitcdf/` e `src/distribution_lab/`): isola o código distribuído de testes, scripts e amostras locais.
- **Metadados padronizados (PEP 517 / PEP 518 / PEP 621)**: `pyproject.toml` declara `name = "fitcdf"`, `setuptools.build_meta`, `requires-python = ">=3.11"`, `readme` em Markdown, `authors`, `keywords`, `classifiers` e entry points `fitcdf` e `distribution-lab`.
- **Tipagem distribuída (PEP 561)**: marcadores `py.typed` acompanham o wheel (`[tool.setuptools.package-data]`) e o sdist (`MANIFEST.in`), com classificador `Typing :: Typed`.
- **Dependências de desenvolvimento isoladas (PEP 735)**: `[dependency-groups] dev-datasets` mantém ferramentas de preparo local fora dos extras instalados por usuários finais.
- **Artefatos limpos**: `MANIFEST.in` e `include-package-data = false` impedem o empacotamento de `dataset/`, `scripts/`, `tests/`, `examples/`, `docs/` e `specs/` tanto no wheel quanto no sdist.
- **Pronta para publicação futura (ainda não publicada)**: antes de publicar, defina licença (arquivo `LICENSE` + campos PEP 639) e `[project.urls]`, gere/valide os artefatos e teste primeiro no **TestPyPI**.

Para construir, validar e publicar no PyPI com segurança usando **API Token**
via variáveis de ambiente (nunca salve nem versione tokens em arquivos do repositório):

```sh
# 1. Construir sdist e wheel limpos e validar metadados
rm -rf dist/
.venv/bin/python -m build
.venv/bin/python -m twine check dist/*

# 2. (Recomendado) Validar primeiro no TestPyPI
export TWINE_USERNAME=__token__
export TWINE_PASSWORD="<SEU_TOKEN_TESTPYPI>"
.venv/bin/python -m twine upload --repository testpypi dist/*

# 3. Publicar no PyPI oficial (substitua pelo seu API token do PyPI)
export TWINE_USERNAME=__token__
export TWINE_PASSWORD="<SEU_TOKEN_PYPI>"
.venv/bin/python -m twine upload dist/*
```

Em pipelines de CI/CD (como GitHub Actions), prefira **Trusted Publishers (OIDC)**
do PyPI para evitar tokens persistentes.

O adaptador de GPU é opcional: `.venv/bin/python -m pip install -e ".[gpu]"`.
Ele usa CuPy 13.6/CUDA 12 para preservar a compatibilidade do ambiente científico.
Uma instalação bem-sucedida não garante acesso ao dispositivo pelo sistema operacional.

Use `--acelerador cpu` para CPU, `--acelerador gpu` para tentar explicitamente
as reduções GPU compatíveis, ou mantenha `auto`. O modo automático conserva CPU
abaixo de um milhão de observações por política operacional; acima disso exige
runtime válido, concordância numérica e benchmark local favorável. Isso não é
um limiar estatístico nem uma otimização por identidade do dataset.

`--trabalhadores` continua configurável. O automático usa até oito processos,
com uma thread numérica por processo. O contexto seguro é `forkserver`, com
fallback `spawn` quando o ambiente restringe sockets locais. O relógio usa uma
thread de apresentação; ela não executa os ajustes. Tempos por etapa e a última
etapa ativa são registrados nas tentativas. O cache de fontes dos gráficos é
reutilizado em pasta temporária gravável quando `MPLCONFIGDIR` não foi informado.

Para contagens Poisson-binomiais, informe `--ensaios-poisson-binomial N` ou
`--probabilidades-poisson-binomial probabilidades.json` (vetor JSON conhecido).
A dimensão não é inferida do maior valor da coluna. Estimação vetorial aceita
até 64 ensaios; vetores conhecidos podem ter até 10.000. Esses são limites
computacionais declarados do adaptador, não limites matemáticos da distribuição.

Os comandos `estimate`, `describe` e `bootstrap` mantêm seus esquemas JSON de
compatibilidade. Use `analisar` e `comparar` para os rankings do catálogo atual.

## Especificação e limites das comparações de distribuições

As bases públicas mantidas no repositório fonte em `dataset/` (sorteios da
CAIXA, Vigitel, controles e ensaios do NIST e dados de supercondutividade) e os
scripts em `scripts/` (`preparar_datasets.py`, `preparar_saude.py`,
`avaliar_datasets.py`, `analisar_datasets.py`) existem **exclusivamente para a
etapa de desenvolvimento e validação** e não acompanham a biblioteca instalada.
As fichas registram origem, hashes e hipóteses de referência quando disponíveis.
[Catálogo de datasets](dataset/README.md). `scripts/avaliar_datasets.py` compara
modelos de referência em modos livre e parametrizado. A posição observada de uma
família conhecida é um dos resultados da avaliação.

- [Constituição](.specify/memory/constitution.md).
- [Especificação funcional](specs/001-ranking-distribuicoes/especificacao.md).
- [Interface do terminal](specs/001-ranking-distribuicoes/interface-terminal.md).
- [Plano e arquitetura](specs/001-ranking-distribuicoes/plano.md).
- [Tarefas e pendências](specs/001-ranking-distribuicoes/tarefas.md).
- [Validação executada](docs/validacao-ranking.md).
- [Referências científicas](docs/references.md).
- [Suporte, regularidade e parâmetros por família](specs/011-regularidade-suporte-e-parametros/especificacao.md).

Censura, pesos e registro público de famílias customizadas ainda não estão
implementados. Os gráficos e o bootstrap paramétrico estão disponíveis, com
limitações de aplicabilidade explicitadas nas saídas; isso não equivale à
validação especializada de todos os métodos por família. O catálogo completo
está inventariado e suas tentativas são contabilizadas.
[Validação integrada, limitações de GPU e gate de qualidade](docs/validacao-execucao-013.md).

A migração integral para um núcleo estatístico próprio permanece pendente. O
núcleo previsto abrange o catálogo, as distribuições, todos os métodos de
estimação, os diagnósticos, a calibração e o ranking. A versão 0.4.0 ainda usa
`scipy.stats` para famílias e parte dos ajustes. As fórmulas e as escolhas de
parametrização têm fundamentação nos livros de Balakrishnan e Nevzorov e de
Thomopoulos e em artigos específicos por método. [Constituição](.specify/memory/constitution.md) ·
[Livros e referências científicas](docs/references.md#livros-em-pdf).

Cada feature analisada também recebe `pdf.png` e `cdf.png`: o primeiro mostra
o histograma normalizado, a densidade empírica em degraus e os modelos contínuos
ajustados; dados discretos usam massa empírica e PMF. O segundo apresenta a ECDF
e as CDFs ajustadas com o diagnóstico KS. São cópias dos painéis de densidade e
acumulada, disponibilizadas com nomes explícitos. A linha empírica depende das
classes do histograma; não é uma densidade verdadeira conhecida dos dados.


## Gráficos individuais da primeira colocada e das alternativas

Cada feature mantém seus gráficos comparativos e recebe também uma pasta por
modelo selecionado: `modelos/<metodo>/<natureza>/<posição>_<familia>/`.
Cada pasta contém `pdf.png` (PDF ou PMF com dados originais), `cdf.png` (ECDF e
CDF de um único modelo) e `relatorio.md` com parâmetros e justificativa. A
primeira colocada pelo critério em cada grupo sempre recebe esses arquivos.
O ranking serve à comparação exploratória entre candidatas elegíveis.

As posições 2 a 4 só recebem gráficos próprios quando **todas** estas condições
forem satisfeitas em relação a **cada** posição superior:

- Diferença absoluta no critério dentro da tolerância: padrão 2 unidades para AIC/AICc.
- Diferença absoluta entre estatísticas KS de até 0,01 por padrão.
- Menor duração total da tentativa nesta execução.
- Menos avaliações do objetivo e número de parâmetros livres não maior.

O relatório mostra valores, limites e verificações por par, inclusive por que
uma candidata não foi selecionada. Dados de custo ausentes impedem comprovar a
vantagem; não são tratados como zero. As comparações são de **menor esforço de
estimação observado**, não de dificuldade matemática. Proximidade entre KS não
significa equivalência das distribuições e dois ajustes próximos podem ser ruins.
Tempos sofrem influência do hardware e concorrência. Fontes SciSpace e DOI constam
na [fundamentação](docs/referencias-alternativas-017.md) e nos relatórios gerados.

Limiares podem ser informados por critério, sem mudar a ordenação:

```sh
.venv/bin/fitcdf analisar dataset/nist_lognormal/dados.csv \
  --colunas valor --tolerancia-criterio-alternativas aic=2 \
  --tolerancia-ks-alternativas 0.01
```

BIC, objetivo de espaçamentos e distâncias exigem tolerância explicitamente
configurada (`bic=2`, `objetivo=0.01`, `distancia=0.01`, por exemplo); esses valores
são escolhas operacionais do usuário nas unidades de cada critério. O padrão não
transfere a convenção AIC para esses critérios. A opção é repetível. As escolhas
efetivas e cada decisão ficam no JSON e no log; o manifesto localiza os artefatos.

As avaliações contadas são do ajuste principal; não somam bootstrap ou gráficos.
Veja a [validação com exemplos reais de inclusão e exclusão](docs/validacao-modelos-individuais-017.md).


## Executar todas as bases de validação em lote (somente desenvolvimento)

> **Uso interno de desenvolvimento e validação:** este script e o manifesto
> `dataset/lote.json` existem apenas no repositório fonte para validar a
> biblioteca nas bases locais de desenvolvimento e **não fazem parte da
> biblioteca distribuída**.

```sh
.venv/bin/python scripts/analisar_datasets.py
```

O manifesto [dataset/lote.json](dataset/lote.json) declara os onze arquivos e
as features selecionadas: `quantidade_pares` nas duas loterias, `valor` nas sete
bases NIST, `fumante` no Vigitel e `critical_temp` na supercondutividade. Edite
as listas `colunas` para escolher outras features. São configurações de exemplos;
o motor não escolhe famílias ou parâmetros pela identidade de cada dataset.

O lote usa todas as famílias, AIC e verossimilhança por padrão; executa uma base
por vez, mantendo o paralelismo interno e teto de 600 segundos por tentativa.
Uma base com erro não impede a seguinte. Ctrl+C interrompe e preserva o índice
parcial. O script não exclui resultados anteriores.

Saídas em `resultados/lote-<UTC>-<id>/<dataset>/`: `resultados/` com relatórios e
gráficos por feature, `console.txt` com a conclusão textual também exibida na tela,
e `auditoria.jsonl`. O progresso permanece em tela e seus eventos no log. O índice
do lote contém `resumo_lote.md` e `resumo_lote.json` com códigos, tempos e caminhos.

Para conferir o plano sem executar ou criar arquivos:

```sh
.venv/bin/python scripts/analisar_datasets.py --listar
```

Opções: `--datasets nist_lognormal nist_normal`, `--familias norm lognorm`,
`--trabalhadores 4`, `--tempo-limite 120`, `--acelerador cpu`, `--orcamento 6000`,
`--manifesto outro_lote.json` e `--resultados outra_pasta`. Um manifesto externo
usa arquivos relativos à própria pasta do manifesto ou caminhos absolutos.

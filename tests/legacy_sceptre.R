# Optional differential test. Run with RAPIDGLM_CLI pointing to a built CLI
# and SCEPTRE 0.99.0 installed in the calling R library.
cli <- normalizePath(Sys.getenv("RAPIDGLM_CLI"),mustWork=TRUE)
work <- tempfile("legacy-crt-")
dir.create(work)
setwd(work)
suppressPackageStartupMessages({library(sceptre);library(Matrix)})
stopifnot(packageVersion("sceptre")=="0.99.0")
set.seed(31415)
n <- 2500
cov <- data.frame(x=rnorm(n), b=rbinom(n,1,.4))
id <- paste0("c",seq_len(n))
rownames(cov) <- id
a <- rbinom(n,1,plogis(-2+.2*cov$x))
b <- rbinom(n,1,.14)
g <- rbind(g1=a, g2=b, g3=rbinom(n,1,.1), g4=rbinom(n,1,.06), g5=1)
sets <- c("A","B","C")
targets <- data.frame(grna_id=rownames(g), grna_target=c("A","B","C","C","bg"))
y <- sapply(seq(-.45,.45,length.out=12), function(v)
  rnbinom(n, size=4, mu=4*exp(.22*cov$x+.1*cov$b+v*a-v*b)))
y <- rbind(t(y),rpois(n, 8), rpois(n, .1+.22*a))
y[14,which(a==1)[1]] <- 40
rownames(y) <- paste0("r",seq_len(nrow(y)))
colnames(y) <- colnames(g) <- id
g <- Matrix(g,sparse=TRUE)
y <- Matrix(y,sparse=TRUE)
listed <- expand.grid(grna_target=sets,response_id=rownames(y),stringsAsFactors=FALSE)
w <- function(x,path,header=TRUE) write.table(x,path,quote=FALSE,row.names=FALSE,col.names=header,sep="\t")
options(digits=17)
invisible(writeMM(g,"calls.mtx"))
invisible(writeMM(y,"rna.mtx"))
w(data.frame(id=rownames(g),target=targets$grna_target,non_targeting=0),"groups.tsv")
w(data.frame(response=match(listed$response_id,rownames(y))-1,target=listed$grna_target,kind="discovery"),"pairs.tsv")
w(cbind(1,cov),"design.tsv",FALSE)
for(s in c("both","left","right")){
 obj <- import_data(y,g*5,targets,moi="high",extra_covariates=cov)
 obj <- set_analysis_parameters(obj,discovery_pairs=listed,formula_object=~x+b,side=s,
             control_group="complement",resampling_mechanism="crt")
 obj <- assign_grnas(obj,method="thresholding",threshold=5L,print_progress=FALSE)
 obj <- run_qc(obj,response_n_umis_range=c(0,1),response_n_nonzero_range=c(0,1),p_mito_threshold=1)
 obj <- run_discovery_analysis(obj,output_amount=2,print_progress=FALSE,parallel=FALSE)
 result <- as.data.frame(get_result(obj,"run_discovery_analysis"))

 cfg <- list(assignments="calls.mtx",responses="rna.mtx",design="design.tsv",
             guides="groups.tsv",pairs="pairs.tsv",moi="high",cell_qc=FALSE,
             side=s,effect_fits="none",threads=2,output="out")
 jsonlite::write_json(cfg,"test.json",auto_unbox=TRUE)
 stopifnot(system2(cli,c("sceptre","test.json","--legacy"))==0L)
 out <- read.delim("out.tsv")
 at <- match(paste0(out$target,"/",out$response+1),
             paste0(result$grna_target,"/",substring(result$response_id,2)))
 stopifnot(!anyNA(at),!anyDuplicated(at),nrow(out)==nrow(listed))
 ref <- result[at,]
 stage <- ifelse(out$draws==499,1L,ifelse(out$approximation==1,2L,3L))
 stopifnot(all(stage==ref$stage),all(out$status=="ok"),
           all(abs(out$statistic-ref$z_orig)<1e-7),
           all(abs(out$p_value-ref$p_value)<1e-13+1e-6*ref$p_value))
 if(s=="both") stopifnot(setequal(stage,1:3))
}
message("SCEPTRE 0.99.0 stage, statistic and p-value checks passed")

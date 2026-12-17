# Rebuild numerical oracle fixtures with R viper; never sourced by Python code.
# From repository root: Rscript python/tests/generate_r_fixtures.R
suppressPackageStartupMessages(library(viper))
output <- "python/tests/fixtures"
dir.create(output, recursive=TRUE, showWarnings=FALSE)
write_mat <- function(x, name) write.table(x, file.path(output, paste0(name, ".tsv")),
                                          sep="\t", quote=FALSE, col.names=NA)
set.seed(719)
x <- matrix(round(rnorm(96 * 11), 1), 96, 11,
            dimnames=list(paste0("G", 1:96), paste0("C", 1:11)))
# Make the unsigned rank shifts differ across samples, exercising both aREA paths.
x[1:25, 1] <- min(x[, 1])
x[76:96, 1] <- max(x[, 1])
x[, 11] <- 0
reg <- list(G1=list(tfmode=setNames(seq(-.95,.95,length.out=40), paste0("G", 2:41)), likelihood=seq(.2,1,length.out=40)),
            G2=list(tfmode=setNames(rep(1,30), paste0("G", 30:59)), likelihood=seq(.25,1,length.out=30)),
            G3=list(tfmode=setNames(rep(0,27), paste0("G", 50:76)), likelihood=seq(.4,1,length.out=27)),
            tiny=list(tfmode=setNames(c(-1,1,0), paste0("G", 90:92)), likelihood=c(1,.5,.2)))
class(reg) <- "regulon"
write_mat(x, "expression")
edges <- do.call(rbind, lapply(names(reg), function(name) data.frame(regulator=name, target=names(reg[[name]]$tfmode),
                                                                   tfmode=reg[[name]]$tfmode, likelihood=reg[[name]]$likelihood)))
write.table(edges, file.path(output,"regulons.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
for (method in c("matrix", "loop")) {
  score <- aREA(x, reg, method=method, minsize=5)
  write_mat(score$es, paste0("area_",method,"_es"))
  write_mat(score$nes, paste0("area_",method,"_nes"))
}
write_mat(viper(x,reg,minsize=5,verbose=FALSE),"viper_filtered")
write_mat(viper(x,reg,minsize=5,eset.filter=FALSE,verbose=FALSE),"viper_unfiltered")
write_mat(viper(x,reg,minsize=5,method="scale",verbose=FALSE),"viper_scale")
write_mat(viper(x,reg,minsize=10,adaptive.size=TRUE,verbose=FALSE),"viper_adaptive")
reg2 <- reg[c("G1","G2")]
reg2$G1$tfmode <- -reg2$G1$tfmode
reg2$G2$likelihood <- rev(reg2$G2$likelihood)
write_mat(viper(x,list(reg,reg2),minsize=5,verbose=FALSE),"viper_meta")
write_mat(viper(x,c(reg,reg2),minsize=5,verbose=FALSE),"viper_pool")
pruned <- pruneRegulon(reg,cutoff=8,adaptive=TRUE,eliminate=TRUE)
write_mat(viper(x,pruned,minsize=3,verbose=FALSE),"viper_pruned")
write_mat(cor(x[,1:5],x[,6:10]),"pearson")
write_mat(cor(x[,1:5],x[,6:10],method="spearman"),"spearman")

# Validate the constrained ECM in TFscore on varied but nondegenerate correlations.
set.seed(91)
correlations <- c(rnorm(120,-.5,.1),rnorm(180,0,.15),rnorm(140,.5,.1))
fit <- mixtools::normalmixEM(correlations,mu=c(-.5,0,.5),sigma=c(.15,.25,.15),lambda=c(.2,.4,.4),
                             mean.constr=c(NA,0,NA),maxit=1000,verb=FALSE)
write.table(data.frame(correlation=correlations),file.path(output,"tfmode_correlations.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
write.table(data.frame(mu=fit$mu,sigma=fit$sigma,weight=fit$lambda),file.path(output,"tfmode_fit.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
writeLines(paste("Generated using R",getRversion(),"and viper",packageVersion("viper")),file.path(output,"VERSION.txt"))

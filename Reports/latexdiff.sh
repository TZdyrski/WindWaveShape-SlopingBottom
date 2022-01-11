latexdiff-vc --git -r $1 -t CFONT --append-safecmd='pdv,SI,num' \
  --config="PICTUREENV=(?:picture|DIFnomarkup|spreadtab)[\w\d*@]*" $2

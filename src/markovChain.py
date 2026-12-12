#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import igraph
import nltk
import numpy as np
import sys
from argparse import RawTextHelpFormatter
import complexNetwork
import pandas as pd
from collections import Counter

class MarkovChain:

	def __init__( self, path,outputfile, word):
	
		self.path				=	path		
		self.outputfile			=	outputfile		
		self.numberOfWords		=	len (word)
		self.word_freqs_dict	=	dict(Counter(word))
		self.word				=	list(set(word))
		self.distinctWord		=	len(word)
		self.n					=	len(word)
		self.id_list			=	list(range(0,self.n))
		self.word_dict			=	dict(zip(word, self.id_list))
		self.tweets				=	[]
		self.cn	=	complexNetwork.ComplexNetwork(self.path, self.outputfile)

		self.cn.add_vertices(self.n)
		self.cn.set_vs("label",word)
		self.cn.set_vs("wid",self.id_list)
		self.x			=	[]
		self.y			=	[]
		self.w			=	[]


	def makingEdges(self, t_id_list ,tweet):

		w	=	[]
		for index in  range(0, ( len(tweet)-1 )	):
			i	=	self.word_dict.get(tweet[index])
			j	=	self.word_dict.get(tweet[index+1])
			w.append(	( i,j)	)
			self.x.append(i)
			self.y.append(j)
			self.w.append(1)

		self.tweets.append(	[ t_id_list, w	]	) 	
		

	def addingEdges(self):

		df			=	pd.DataFrame({ 'w':self.w,'y':self.y,'x':self.x},dtype=int)
		weight		=	pd.DataFrame({'weight' : df.groupby( [ "x", "y"] )['w'].sum()}, dtype=int).sort_values(by='weight', ascending=False) 
		print ("Making edges...\n")
		numberOfEdges = len(weight.index.values)

		print ("Number of vertices:\t%d" % (self.n))
		print ("Number of edges:\t%d" % (numberOfEdges))

		self.word_dict	=	[]
		self.id_list	=	[]
		self.word		=	[]

		print ("Adding edges to graph...\n")		


		for i in range(0, numberOfEdges ):
			s	=	weight.index.values[i][0]
			t	=	weight.index.values[i][1]
			w	=	weight.values[i][0]
			self.cn.add_edge(s,t,w)
			#print("%d/%d" % (i+1,numberOfEdges ))

	def  save_edges(self,path, filename):
			self.cn.save_edges(path, filename)

	def export(self,path):	
		pass
		#print ("Exporting gml file graph...\n")
		#self.cn.export(self.outputfile+"_markov", "gml",path)

		#print ("Exporting net file graph...\n")
		#cn.export(outputfile+"_markov", "net", markov=True )
		#cn.plot(outputfile+"_markov",	mylayout="large" , membership=None)

		#print ("Saving pickle file graph object...\n")
		#self.cn.writePickle(self.outputfile)


	def communityDetection(self,path, algorithm):
		self.cn.communityDetection(path,algorithm, self.word_freqs_dict, self.tweets )
		pass



